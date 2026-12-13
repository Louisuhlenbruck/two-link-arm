"""
Animations for the 2-link arm.

    python animate.py            # arm traces a circle (live window)
    python animate.py --save     # same, but saved as assets/arm_circle.gif
    python animate.py --mouse    # arm follows your mouse pointer

Both modes use inverse kinematics every frame: we decide where the hand
should be, ik() tells us the joint angles, and we draw the arm in that pose.
"""

# argparse reads command-line options like --save and --mouse.
import argparse
# pathlib handles file paths in a way that works on every operating system.
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
# FuncAnimation calls an update function once per frame to animate a plot.
# PillowWriter turns those frames into a GIF file.
from matplotlib.animation import FuncAnimation, PillowWriter

from arm import L1, L2, ik

# Where the GIF is saved (inside the repo, so the README can show it).
GIF_PATH = Path(__file__).parent / "assets" / "arm_circle.gif"

# The circle the hand traces. Its distance from the base stays between
# |center| - radius = 0.62 and |center| + radius = 1.62, so every point is
# inside the reachable ring 0.2 < r < 1.8.
CIRCLE_CENTER = (1.0, 0.4)
CIRCLE_RADIUS = 0.5
N_FRAMES = 120  # frames for one full circle (4 s at 30 frames per second)


def joint_points(theta1, theta2):
    """Return the x and y lists of the 3 joints: base, elbow, hand."""
    elbow_x = L1 * np.cos(theta1)
    elbow_y = L1 * np.sin(theta1)
    hand_x = elbow_x + L2 * np.cos(theta1 + theta2)
    hand_y = elbow_y + L2 * np.sin(theta1 + theta2)
    return [0, elbow_x, hand_x], [0, elbow_y, hand_y]


def setup_plot(title):
    """Create the figure: axes, workspace limits and empty artists.

    "Artists" are the things matplotlib draws (lines, text). We create them
    once with no data and only change their data each frame, which is much
    faster than redrawing everything.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    reach = L1 + L2
    ax.set_xlim(-reach - 0.2, reach + 0.2)
    ax.set_ylim(-reach - 0.2, reach + 0.2)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_title(title)

    # The workspace: the hand can reach any point between these two circles.
    angles = np.linspace(0, 2 * np.pi, 200)
    for radius in (L1 + L2, abs(L1 - L2)):
        ax.plot(radius * np.cos(angles), radius * np.sin(angles),
                "--", color="gray", linewidth=1)

    # Elbow-down solution, drawn faint, to show IK has two answers.
    ghost, = ax.plot([], [], "o-", color="gray", alpha=0.35, linewidth=4)
    # Elbow-up solution, the "real" arm.
    arm_line, = ax.plot([], [], "o-", color="tab:blue", linewidth=6,
                        markersize=9, markerfacecolor="white")
    # Text in the corner showing the current joint angles.
    info = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top",
                   family="monospace")
    return fig, ax, arm_line, ghost, info


def show_pose(target_x, target_y, arm_line, ghost, info):
    """Solve IK for the target and move both arm drawings there.

    Returns False if the target is out of reach (the arm then stays put).
    """
    try:
        (t1_up, t2_up), (t1_down, t2_down) = ik(target_x, target_y)
    except ValueError:
        info.set_text("out of reach")
        info.set_color("tab:red")
        return False

    arm_line.set_data(*joint_points(t1_up, t2_up))
    ghost.set_data(*joint_points(t1_down, t2_down))
    info.set_color("black")
    info.set_text(f"θ1 = {np.degrees(t1_up):7.1f}°\n"
                  f"θ2 = {np.degrees(t2_up):7.1f}°")
    return True


def circle_animation(save):
    """The hand traces a circle; optionally save it as a GIF."""
    fig, ax, arm_line, ghost, info = setup_plot("2-link arm tracing a circle (IK)")

    # Precompute all target points on the circle.
    t = np.linspace(0, 2 * np.pi, N_FRAMES, endpoint=False)
    xs = CIRCLE_CENTER[0] + CIRCLE_RADIUS * np.cos(t)
    ys = CIRCLE_CENTER[1] + CIRCLE_RADIUS * np.sin(t)

    # The desired path (dotted) and the path the hand actually drew (red).
    ax.plot(np.append(xs, xs[0]), np.append(ys, ys[0]), ":", color="gray")
    trail, = ax.plot([], [], color="tab:red", linewidth=2)

    def update(frame):
        # Called once per frame with frame = 0, 1, 2, ...
        show_pose(xs[frame], ys[frame], arm_line, ghost, info)
        trail.set_data(xs[:frame + 1], ys[:frame + 1])
        # Return the artists that changed (needed for blit=True).
        return arm_line, ghost, trail, info

    # interval = milliseconds between frames (1000 / 30 fps ≈ 33 ms).
    anim = FuncAnimation(fig, update, frames=N_FRAMES, interval=33, blit=True)

    if save:
        GIF_PATH.parent.mkdir(exist_ok=True)
        anim.save(GIF_PATH, writer=PillowWriter(fps=30), dpi=80)
        print(f"Saved {GIF_PATH}")
    else:
        plt.show()


def mouse_follow():
    """The hand follows the mouse pointer inside the plot."""
    fig, ax, arm_line, ghost, info = setup_plot("Move your mouse: the arm follows (IK)")
    target_dot, = ax.plot([], [], "x", color="tab:red", markersize=10)

    def on_move(event):
        # xdata / ydata are the mouse position in plot coordinates; they are
        # None while the pointer is outside the plot area.
        if event.xdata is None or event.ydata is None:
            return
        target_dot.set_data([event.xdata], [event.ydata])
        show_pose(event.xdata, event.ydata, arm_line, ghost, info)
        fig.canvas.draw_idle()  # redraw as soon as matplotlib has time

    # Ask matplotlib to call on_move every time the mouse moves.
    fig.canvas.mpl_connect("motion_notify_event", on_move)
    show_pose(1.0, 0.8, arm_line, ghost, info)  # start pose
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Animate the 2-link arm.")
    parser.add_argument("--save", action="store_true",
                        help="save the circle animation as a GIF")
    parser.add_argument("--mouse", action="store_true",
                        help="make the arm follow the mouse")
    args = parser.parse_args()

    if args.mouse:
        mouse_follow()
    else:
        circle_animation(save=args.save)
