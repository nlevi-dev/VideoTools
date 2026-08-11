#!/home/levente/miniconda3/envs/tf21/bin/python
"""Common video utilities: open video with seekbar + bbox selector."""
import cv2

WINDOW = "VideoTools"
_drawing = False
_bbox = None  # (x, y, w, h)
_start = None


def _mouse_cb(event, x, y, flags, param):
    global _drawing, _bbox, _start
    if event == cv2.EVENT_LBUTTONDOWN:
        _drawing = True
        _start = (x, y)
        _bbox = None
    elif event == cv2.EVENT_MOUSEMOVE and _drawing:
        _bbox = (*_start, x - _start[0], y - _start[1])
    elif event == cv2.EVENT_LBUTTONUP:
        _drawing = False
        _bbox = (*_start, x - _start[0], y - _start[1])


def select_bbox(video_path: str) -> tuple[int, int, int, int]:
    """Open video with seekbar; drag to draw bbox. Press ENTER to confirm."""
    global _bbox, _drawing, _start
    _bbox = None

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, _mouse_cb)
    cv2.createTrackbar("Frame", WINDOW, 0, total - 1, lambda _: None)

    pos = -1
    frame = None
    while True:
        tb = cv2.getTrackbarPos("Frame", WINDOW)
        if tb != pos:
            pos = tb
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ret, frame = cap.read()
            if not ret:
                frame = None

        if frame is None:
            cv2.waitKey(30)
            continue

        display = frame.copy()
        if _bbox:
            x, y, w, h = _bbox
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.putText(display, "Drag bbox, ENTER to confirm, Q to quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(WINDOW, display)

        key = cv2.waitKey(30) & 0xFF
        if key == 13 and _bbox:  # ENTER
            break
        if key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            raise SystemExit("Cancelled")

    cap.release()
    cv2.destroyAllWindows()

    x, y, w, h = _bbox
    # normalise negative w/h from right-to-left / bottom-to-top draws
    if w < 0:
        x, w = x + w, -w
    if h < 0:
        y, h = y + h, -h
    result = (x, y, w, h)
    print(f"bbox: {list(result)}")
    return result
