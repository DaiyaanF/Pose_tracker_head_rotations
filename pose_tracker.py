import argparse
import math
import os
import time
import urllib.request
from collections import deque
from itertools import permutations

import cv2
import numpy as np
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options
from mediapipe.tasks.python.vision import pose_landmarker
#made by William Baranano :D
MODEL_URL = (
	"https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
	"pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

NOSE = 0
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24

HAV_EVENT_THRESHOLD_DEG_S = 15.0
HAV_SLOW_THRESHOLD_DEG_S = 25.0
HAV_EVENT_MIN_DURATION_S = 0.5
HAV_EVENT_END_THRESHOLD_DEG_S = 9.0
WB_TORSO_ANGULAR_THRESHOLD_DEG_S = 15.0
WB_TORSO_TRANSLATION_THRESHOLD = 0.03
WINDOW_SECONDS = 60.0
EMA_ALPHA = 0.25
MAX_POSES = 4
MAX_TRACK_DISTANCE = 0.12
TRACK_TTL_S = 4.0
# How long to keep a lost track available for re-association before permanently retiring it.
# Set high so a person who leaves and returns later (e.g. after a cut) reclaims their ID.
LOST_TTL_S = 600.0
# Slightly wider radius when re-associating a lost track (they may re-enter from a different spot).
MAX_LOST_DISTANCE = 0.20
# Appearance matching — colour histogram of each person's torso region.
# Bhattacharyya distance: 0.0 = identical, 1.0 = completely different.
APPEARANCE_THRESHOLD = 0.45
APPEARANCE_ALPHA = 0.15        # EMA weight when updating stored appearance
APPEARANCE_MIN_FRAMES = 15     # frames of data needed before trusting appearance for matching
CUT_DIFF_THRESHOLD = 25.0      # mean absolute pixel diff that signals a camera cut


class PersonState:
	def __init__(self, person_id: int, timestamp_s: float) -> None:
		self.person_id = person_id
		self.prev_time = timestamp_s
		self.prev_head_angles = None
		self.prev_torso_angles = None
		self.prev_mid_hip = None
		self.current_event_start = None
		self.current_event_max_trunk_ang = 0.0
		self.current_event_max_trunk_trans = 0.0
		self.events = deque()
		self.total_events = 0
		self.head_ang_vel_ema = 0.0
		self.torso_ang_vel_ema = 0.0
		self.last_log_time = 0.0
		self.last_console_time = 0.0
		self.last_seen = timestamp_s
		self.last_pos = None
		self.appearance: np.ndarray | None = None  # normalised HSV histogram of full body
		self.appearance_frames: int = 0            # frames of appearance data accumulated


def _compute_appearance(frame: np.ndarray, landmarks) -> np.ndarray | None:
	"""Return a normalised HSV colour histogram from the full visible body bounding box.

	Using the whole body (including face/hair) is much more distinctive than the
	torso alone because astronauts in similar dark suits are mainly told apart by
	their face, skin tone, and hair colour/length.
	"""
	h, w = frame.shape[:2]
	visible = [
		(int(lm.x * w), int(lm.y * h))
		for lm in landmarks
		if lm.visibility > 0.3
	]
	if len(visible) < 4:
		return None
	xs = [p[0] for p in visible]
	ys = [p[1] for p in visible]
	x1 = max(0, min(xs) - 10)
	x2 = min(w, max(xs) + 10)
	y1 = max(0, min(ys) - 10)
	y2 = min(h, max(ys) + 10)
	if x2 <= x1 or y2 <= y1:
		return None
	roi = frame[y1:y2, x1:x2]
	if roi.size == 0:
		return None
	hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
	hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
	cv2.normalize(hist, hist)
	return hist.flatten().astype(np.float32)


def _appearance_dist(h1: np.ndarray | None, h2: np.ndarray | None) -> float:
	"""Bhattacharyya distance between two histograms (0=identical, 1=different)."""
	if h1 is None or h2 is None:
		return 1.0
	return float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))


def _match_tracks(states: dict[int, PersonState], detections, timestamp_s: float):
	assigned = {}
	used_tracks = set()

	for det_index, det_pos, _app in detections:
		best_id = None
		best_dist = None
		for person_id, state in states.items():
			if person_id in used_tracks or state.last_pos is None:
				continue
			dx = det_pos[0] - state.last_pos[0]
			dy = det_pos[1] - state.last_pos[1]
			dist = math.sqrt(dx * dx + dy * dy)
			if best_dist is None or dist < best_dist:
				best_dist = dist
				best_id = person_id
		if best_id is not None and best_dist is not None and best_dist <= MAX_TRACK_DISTANCE:
			assigned[det_index] = best_id
			used_tracks.add(best_id)

	return assigned


def _match_lost_tracks(
	lost_states: dict[int, tuple["PersonState", float]],
	detections,
	unassigned: set,
):
	"""Re-associate detections with the lost-track pool using optimal assignment.

	Builds a cost matrix (unmatched detections × lost tracks) then evaluates every
	possible pairing to find the globally minimal-cost assignment.  This prevents
	greedy errors where detection A steals the wrong lost track and forces detection B
	to create a new ID (the classic ID-swap bug).

	A pair is only eligible when appearance is confident (>= APPEARANCE_MIN_FRAMES and
	distance < APPEARANCE_THRESHOLD) OR position is close (< MAX_LOST_DISTANCE).
	"""
	if not unassigned or not lost_states:
		return {}

	det_list  = [(idx, pos, app) for idx, pos, app in detections if idx in unassigned]
	lost_list = list(lost_states.items())   # [(pid, (state, time_lost)), ...]
	n_det  = len(det_list)
	n_lost = len(lost_list)

	INF = 1e9
	cost = [[INF] * n_lost for _ in range(n_det)]
	for i, (_, det_pos, det_app) in enumerate(det_list):
		for j, (_, (state, _)) in enumerate(lost_list):
			if state.last_pos is None:
				continue
			pos_dist = math.sqrt(
				(det_pos[0] - state.last_pos[0]) ** 2
				+ (det_pos[1] - state.last_pos[1]) ** 2
			)
			app_dist = _appearance_dist(det_app, state.appearance)

			if state.appearance_frames >= APPEARANCE_MIN_FRAMES:
				# Established track: appearance is authoritative.
				# Position is a tiny tiebreaker only — never let it override appearance.
				# A wrong-person with closer position must still lose to the right person
				# with good appearance.
				if app_dist > APPEARANCE_THRESHOLD and pos_dist > MAX_LOST_DISTANCE:
					continue  # neither signal good enough
				cost[i][j] = app_dist * 5.0 + pos_dist * 0.2
			else:
				# Not enough appearance data yet — fall back to position only.
				if pos_dist > MAX_LOST_DISTANCE:
					continue
				cost[i][j] = pos_dist

	# Evaluate every combination of (n_det choose min) lost-track assignments
	# and keep the globally cheapest valid one.  Max 4 people → 4! = 24 checks.
	best_assignment: list[int] | None = None
	best_total = INF
	for perm in permutations(range(n_lost), min(n_det, n_lost)):
		total = sum(cost[i][perm[i]] for i in range(min(n_det, n_lost)))
		if total < best_total:
			best_total = total
			best_assignment = list(perm)

	reassigned: dict[int, int] = {}
	if best_assignment is not None:
		for i, j in enumerate(best_assignment):
			if cost[i][j] < INF:
				reassigned[det_list[i][0]] = lost_list[j][0]

	return reassigned


def ensure_model(model_path: str) -> None:
	if os.path.exists(model_path):
		return
	os.makedirs(os.path.dirname(model_path), exist_ok=True)
	urllib.request.urlretrieve(MODEL_URL, model_path)


def draw_pose(frame, landmarks, connections) -> None:
	h, w = frame.shape[:2]
	for lm in landmarks:
		x = int(lm.x * w)
		y = int(lm.y * h)
		if 0 <= x < w and 0 <= y < h:
			cv2.circle(frame, (x, y), 2, (255, 0, 0), -1)

	for conn in connections:
		start = landmarks[conn.start]
		end = landmarks[conn.end]
		x1, y1 = int(start.x * w), int(start.y * h)
		x2, y2 = int(end.x * w), int(end.y * h)
		if 0 <= x1 < w and 0 <= y1 < h and 0 <= x2 < w and 0 <= y2 < h:
			cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)


def _avg(a, b):
	return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5)


def _sub(a, b):
	return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _wrap_angle(delta):
	while delta > math.pi:
		delta -= 2.0 * math.pi
	while delta < -math.pi:
		delta += 2.0 * math.pi
	return delta


def _angles_from_landmarks(landmarks):
	nose = (landmarks[NOSE].x, landmarks[NOSE].y, landmarks[NOSE].z)
	left_ear = (landmarks[LEFT_EAR].x, landmarks[LEFT_EAR].y, landmarks[LEFT_EAR].z)
	right_ear = (landmarks[RIGHT_EAR].x, landmarks[RIGHT_EAR].y, landmarks[RIGHT_EAR].z)
	mid_ear = _avg(left_ear, right_ear)
	ear_vec = _sub(right_ear, left_ear)
	nose_vec = _sub(nose, mid_ear)
	roll = math.atan2(ear_vec[1], ear_vec[0])
	yaw = math.atan2(nose_vec[0], -nose_vec[2] if nose_vec[2] != 0 else -1e-6)
	pitch = math.atan2(nose_vec[1], -nose_vec[2] if nose_vec[2] != 0 else -1e-6)
	return (yaw, pitch, roll)


def _torso_angles_and_center(landmarks):
	left_shoulder = (
		landmarks[LEFT_SHOULDER].x,
		landmarks[LEFT_SHOULDER].y,
		landmarks[LEFT_SHOULDER].z,
	)
	right_shoulder = (
		landmarks[RIGHT_SHOULDER].x,
		landmarks[RIGHT_SHOULDER].y,
		landmarks[RIGHT_SHOULDER].z,
	)
	left_hip = (landmarks[LEFT_HIP].x, landmarks[LEFT_HIP].y, landmarks[LEFT_HIP].z)
	right_hip = (landmarks[RIGHT_HIP].x, landmarks[RIGHT_HIP].y, landmarks[RIGHT_HIP].z)
	shoulder_vec = _sub(right_shoulder, left_shoulder)
	mid_shoulder = _avg(left_shoulder, right_shoulder)
	mid_hip = _avg(left_hip, right_hip)
	torso_vec = _sub(mid_shoulder, mid_hip)
	roll = math.atan2(shoulder_vec[1], shoulder_vec[0])
	yaw = math.atan2(shoulder_vec[0], -shoulder_vec[2] if shoulder_vec[2] != 0 else -1e-6)
	pitch = math.atan2(torso_vec[1], -torso_vec[2] if torso_vec[2] != 0 else -1e-6)
	return (yaw, pitch, roll), mid_hip


def _angular_speed(prev_angles, angles, dt):
	if prev_angles is None or dt <= 0:
		return 0.0
	dyaw = _wrap_angle(angles[0] - prev_angles[0])
	dpitch = _wrap_angle(angles[1] - prev_angles[1])
	droll = _wrap_angle(angles[2] - prev_angles[2])
	magnitude = math.sqrt(dyaw * dyaw + dpitch * dpitch + droll * droll)
	return math.degrees(magnitude) / dt




def _open_capture(video_path: str | None) -> cv2.VideoCapture:
	if video_path:
		return cv2.VideoCapture(video_path)
	return cv2.VideoCapture(0)


def _get_timestamp(now: float, cap: cv2.VideoCapture, use_video_ts: bool) -> float:
	if use_video_ts:
		pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
		if pos_ms > 0:
			return pos_ms / 1000.0
	return now


def _parse_time(value: str) -> float:
	"""Accept MM:SS or a plain number of seconds and return seconds as float."""
	if ":" in value:
		parts = value.split(":")
		return int(parts[0]) * 60.0 + float(parts[1])
	return float(value)


def main() -> None:
	parser = argparse.ArgumentParser(description="Pose tracker with metrics.")
	parser.add_argument("--video", help="Path to a video file instead of webcam.")
	parser.add_argument("--start", help="Start time (MM:SS or seconds). Skips earlier frames.")
	parser.add_argument("--end", help="End time (MM:SS or seconds). Stops processing after this.")
	args = parser.parse_args()

	start_s = _parse_time(args.start) if args.start else 0.0
	end_s = _parse_time(args.end) if args.end else None

	script_dir = os.path.dirname(os.path.abspath(__file__))
	model_path = os.path.join(script_dir, "models", "pose_landmarker_lite.task")
	ensure_model(model_path)
	log_path = os.path.join(script_dir, "pose_metrics.txt")

	options = vision.PoseLandmarkerOptions(
		base_options=base_options.BaseOptions(model_asset_path=model_path),
		running_mode=vision.RunningMode.VIDEO,
		num_poses=MAX_POSES,
		min_pose_detection_confidence=0.5,
		min_pose_presence_confidence=0.5,
		min_tracking_confidence=0.5,
	)

	cap = _open_capture(args.video)
	if not cap.isOpened():
		raise RuntimeError("Could not open video source")
	cap_fps = cap.get(cv2.CAP_PROP_FPS)
	frame_dt = 1.0 / cap_fps if cap_fps and cap_fps > 0 else 1.0 / 30.0

	if start_s > 0.0:
		cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)

	connections = pose_landmarker.PoseLandmarksConnections.POSE_LANDMARKS
	next_person_id = 1
	states: dict[int, PersonState] = {}
	# Tracks that left the frame but haven't timed out yet; value is (state, time_lost).
	lost_states: dict[int, tuple[PersonState, float]] = {}
	log_interval_s = 1.0

	log_file = open(log_path, "a", encoding="utf-8")
	last_timestamp_s = None
	prev_gray: np.ndarray | None = None

	try:
		with vision.PoseLandmarker.create_from_options(options) as landmarker:
			while True:
				ok, frame = cap.read()
				if not ok:
					break

				now = time.time()
				timestamp_s = _get_timestamp(now, cap, args.video is not None)
				if last_timestamp_s is not None and timestamp_s <= last_timestamp_s:
					timestamp_s = last_timestamp_s + frame_dt
				last_timestamp_s = timestamp_s

				if end_s is not None and timestamp_s > end_s:
					break

				# Detect camera cuts: large mean pixel change means positions are
				# no longer valid, so flush active tracks to the lost pool immediately
				# so appearance-based re-association fires on the new angle.
				gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
				if prev_gray is not None:
					if float(np.mean(np.abs(gray - prev_gray))) > CUT_DIFF_THRESHOLD:
						for pid in list(states.keys()):
							lost_states[pid] = (states.pop(pid), timestamp_s)
				prev_gray = gray

				rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
				mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
				timestamp_ms = int(timestamp_s * 1000)
				result = landmarker.detect_for_video(mp_image, timestamp_ms)

				if result.pose_landmarks:
					detections = []
					for idx, landmarks in enumerate(result.pose_landmarks):
						nose = landmarks[NOSE]
						app = _compute_appearance(frame, landmarks)
						detections.append((idx, (nose.x, nose.y), app))

					assigned = _match_tracks(states, detections, timestamp_s)

					# For detections with no active match, try to reclaim a lost track.
					unassigned = {idx for idx, _, _ in detections if idx not in assigned}
					reassigned = _match_lost_tracks(lost_states, detections, unassigned)

					for det_index, det_pos, det_app in detections:
						if det_index in assigned:
							person_id = assigned[det_index]
							state = states[person_id]
						elif det_index in reassigned:
							# Restore the lost track; reset kinematic state so there's no
							# velocity spike from the gap, but preserve ID and event history.
							person_id = reassigned[det_index]
							state, _ = lost_states.pop(person_id)
							state.prev_head_angles = None
							state.prev_torso_angles = None
							state.prev_mid_hip = None
							state.prev_time = timestamp_s
							state.head_ang_vel_ema = 0.0
							state.torso_ang_vel_ema = 0.0
							state.current_event_start = None
							states[person_id] = state
						else:
							person_id = next_person_id
							next_person_id += 1
							state = PersonState(person_id, timestamp_s)
							states[person_id] = state

						landmarks = result.pose_landmarks[det_index]
						draw_pose(frame, landmarks, connections)

						state.last_seen = timestamp_s
						state.last_pos = det_pos

						dt = 0.0 if state.prev_time is None else timestamp_s - state.prev_time
						state.prev_time = timestamp_s

						head_angles = _angles_from_landmarks(landmarks)
						torso_angles, mid_hip = _torso_angles_and_center(landmarks)
						head_ang_vel = _angular_speed(state.prev_head_angles, head_angles, dt)
						torso_ang_vel = _angular_speed(state.prev_torso_angles, torso_angles, dt)
						state.head_ang_vel_ema = (
							EMA_ALPHA * head_ang_vel
							+ (1.0 - EMA_ALPHA) * state.head_ang_vel_ema
						)
						state.torso_ang_vel_ema = (
							EMA_ALPHA * torso_ang_vel
							+ (1.0 - EMA_ALPHA) * state.torso_ang_vel_ema
						)
						if state.prev_mid_hip is None or dt <= 0:
							torso_trans_speed = 0.0
						else:
							dx = mid_hip[0] - state.prev_mid_hip[0]
							dy = mid_hip[1] - state.prev_mid_hip[1]
							torso_trans_speed = math.sqrt(dx * dx + dy * dy) / dt

						state.prev_head_angles = head_angles
						state.prev_torso_angles = torso_angles
						state.prev_mid_hip = mid_hip

						if det_app is not None:
							if state.appearance is None:
								state.appearance = det_app
							else:
								# Build the signature quickly at first, then lock it down.
								# Slow alpha after APPEARANCE_MIN_FRAMES prevents wrong
								# associations from corrupting an established signature.
								alpha = (
									APPEARANCE_ALPHA
									if state.appearance_frames < APPEARANCE_MIN_FRAMES
									else 0.02
								)
								state.appearance = (
									(1.0 - alpha) * state.appearance
									+ alpha * det_app
								)
							state.appearance_frames = min(state.appearance_frames + 1, 10_000)

						if state.head_ang_vel_ema > HAV_EVENT_THRESHOLD_DEG_S:
							if state.current_event_start is None:
								state.current_event_start = timestamp_s
								state.current_event_max_trunk_ang = 0.0
								state.current_event_max_trunk_trans = 0.0
							state.current_event_max_trunk_ang = max(
								state.current_event_max_trunk_ang, state.torso_ang_vel_ema
							)
							state.current_event_max_trunk_trans = max(
								state.current_event_max_trunk_trans, torso_trans_speed
							)
						else:
							if state.current_event_start is not None:
								duration = timestamp_s - state.current_event_start
								if duration >= HAV_EVENT_MIN_DURATION_S:
									is_wb = (
										state.current_event_max_trunk_ang
										>= WB_TORSO_ANGULAR_THRESHOLD_DEG_S
										or state.current_event_max_trunk_trans
										>= WB_TORSO_TRANSLATION_THRESHOLD
									)
									state.events.append((timestamp_s, is_wb))
									state.total_events += 1
									timestamp = time.strftime(
										"%Y-%m-%d %H:%M:%S", time.localtime(now)
									)
									video_ts = f"{int(timestamp_s) // 60:02d}:{timestamp_s % 60:05.2f}"
									log_file.write(
										f"{timestamp}, VTS={video_ts}, ID={person_id}, EVENT=1, TOTAL={state.total_events}\n"
									)
								state.current_event_start = None
								state.current_event_max_trunk_ang = 0.0
								state.current_event_max_trunk_trans = 0.0

						while state.events and timestamp_s - state.events[0][0] > WINDOW_SECONDS:
							state.events.popleft()

						window_events = list(state.events)
						hmf = len(window_events) * (60.0 / WINDOW_SECONDS)
						wb_count = sum(1 for _, is_wb in window_events if is_wb)
						no_count = len(window_events) - wb_count
						wb_no_ratio = wb_count / max(1, no_count)

						overlay_lines = [
							f"ID {person_id} | HAV {state.head_ang_vel_ema:.1f} deg/s",
							f"HMF {hmf:.1f}/min | WB/NO {wb_no_ratio:.2f}",
							f"Total: {state.total_events}",
						]
						center_x = int(det_pos[0] * frame.shape[1])
						center_y = int(det_pos[1] * frame.shape[0])
						y = max(20, center_y - 40)
						for line in overlay_lines:
							cv2.putText(
								frame,
								line,
								(center_x - 70, y),
								cv2.FONT_HERSHEY_SIMPLEX,
								0.5,
								(255, 255, 255),
								2,
							)
							y += 18

						if timestamp_s - state.last_log_time >= log_interval_s:
							timestamp = time.strftime(
								"%Y-%m-%d %H:%M:%S", time.localtime(now)
							)
							video_ts = f"{int(timestamp_s) // 60:02d}:{timestamp_s % 60:05.2f}"
							log_file.write(
								f"{timestamp}, VTS={video_ts}, ID={person_id}, "
								f"HAV={state.head_ang_vel_ema:.2f}, HMF={hmf:.2f}, "
								f"WB_NO={wb_no_ratio:.3f}, TOTAL={state.total_events}\n"
							)
							log_file.flush()
							state.last_log_time = timestamp_s

						if timestamp_s - state.last_console_time >= log_interval_s:
							print(
								f"ID {person_id} | HAV={state.head_ang_vel_ema:.2f} deg/s | "
								f"HMF={hmf:.2f} events/min | WB/NO={wb_no_ratio:.2f} | "
								f"TOTAL={state.total_events}"
							)
							state.last_console_time = timestamp_s

				# Move tracks that haven't been seen recently into the lost pool
				# instead of deleting them, so a returning person reclaims their ID.
				for person_id in list(states.keys()):
					if timestamp_s - states[person_id].last_seen > TRACK_TTL_S:
						lost_states[person_id] = (states.pop(person_id), timestamp_s)

				# Permanently retire lost tracks that have been gone too long.
				for person_id in list(lost_states.keys()):
					_, lost_at = lost_states[person_id]
					if timestamp_s - lost_at > LOST_TTL_S:
						del lost_states[person_id]

				cv2.imshow("Pose Tracker", frame)
				if cv2.waitKey(1) & 0xFF == 27:
					break
	finally:
		log_file.close()

	cap.release()
	cv2.destroyAllWindows()


if __name__ == "__main__":
	main()
