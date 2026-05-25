import time
import threading
import numpy as np
import glfw

from hand_tracker import HandTracker
from sword_formation import SwordFormation
from sword_renderer import SwordRenderer


def map_hand_to_3d(hand_center, depth):
    """Map normalized (0-1) hand coords to 3D world space."""
    x = (hand_center[0] - 0.5) * 5.0
    y = (0.5 - hand_center[1]) * 3.0
    z = (depth - 3.0) * 0.8
    return np.array([x, y, z], dtype=np.float32)


def main():
    tracker = HandTracker()
    formation = SwordFormation(num_swords=36)
    renderer = SwordRenderer(width=1280, height=720)

    renderer.init_gl()
    renderer.running = True

    hand_info = None
    hand_lock = threading.Lock()

    def camera_thread():
        nonlocal hand_info
        while renderer.running:
            result = tracker.process()
            if result is None:
                continue
            info, frame = result
            if info:
                with hand_lock:
                    hand_info = info
            time.sleep(0.005)

    thread = threading.Thread(target=camera_thread, daemon=True)
    thread.start()

    last_time = time.perf_counter()
    frame_count = 0
    fps_update_time = last_time

    while not renderer.should_close() and renderer.running:
        current_time = time.perf_counter()
        dt = current_time - last_time
        last_time = current_time

        if dt > 0.1:
            dt = 0.016

        with hand_lock:
            current_hand_info = hand_info

        # Compute formation
        models = formation.compute_target_formation(current_hand_info, dt)
        renderer.set_sword_models(models)

        # Camera stays at origin so formation moves freely across screen
        renderer.update_camera(dt)
        renderer.render(current_time)

        frame_count += 1
        if current_time - fps_update_time >= 1.0:
            fps = frame_count / (current_time - fps_update_time)
            fc = hand_info.get("finger_count", "?") if hand_info else "?"
            glfw.set_window_title(
                renderer.window,
                f"Sword Array | {fc} fingers | FPS: {fps:.0f}",
            )
            frame_count = 0
            fps_update_time = current_time

    renderer.destroy()
    tracker.release()
    print("Sword Array closed.")


if __name__ == "__main__":
    main()
