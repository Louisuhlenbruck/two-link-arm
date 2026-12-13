# ---------------------------------------------------------------------------
# Imports: load other people's code ("libraries") so we can use it here.
# ---------------------------------------------------------------------------

# numpy = maths library. "as np" gives it a short nickname, so we write
# np.cos(...) instead of numpy.cos(...). np.cos / np.sin work in RADIANS.
import numpy as np

# matplotlib.pyplot = the plotting part of matplotlib. "plt" is the standard
# nickname everyone uses. It draws lines, dots, titles, grids, windows.
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Constants: values that never change while the program runs.
# UPPERCASE names tell the reader "this is a constant" (PEP 8 style guide).
# ---------------------------------------------------------------------------

L1 = 1.0  # length of link 1 (shoulder -> elbow), in metres (or any unit)
L2 = 0.8  # length of link 2 (elbow -> hand), same unit as L1


# "def" defines a function: a named, reusable block of code.
# fk takes two inputs (the joint angles) and gives back the hand position.
def fk(theta1, theta2):
    # The text in triple quotes is a "docstring": built-in documentation.
    # It's what you see when you hover over fk in VS Code, or type help(fk).
    """
    Forward kinematics for a 2-link planar arm.

    Parameters:
    theta1 : float
        Angle of the first joint in radians.
    theta2 : float
        Angle of the second joint in radians.

    Returns:
    (x, y) : tuple
        The (x, y) position of the end effector.
    """
    # Hand x = x-part of link 1 + x-part of link 2.
    #   L1 * cos(theta1)          -> how far link 1 reaches along x
    #   L2 * cos(theta1 + theta2) -> how far link 2 reaches along x.
    #   We ADD the angles because theta2 is measured relative to link 1,
    #   so link 2's absolute angle (from the x-axis) is theta1 + theta2.
    x = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2)

    # Hand y: exactly the same idea, but sin gives the vertical (y) part.
    y = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2)

    # Send both numbers back to whoever called fk, packed as a tuple (x, y).
    # The caller can unpack it: x, y = fk(a, b)
    return (x, y)


# ik is the reverse of fk: given a target (x, y), find the joint angles.
def ik(x, y):
    """
    Inverse kinematics for a 2-link planar arm.

    Parameters:
    x, y : float
        Target position of the end effector.

    Returns:
    list of two (theta1, theta2) tuples, in radians:
        [elbow-up solution (theta2 >= 0), elbow-down solution (theta2 <= 0)].
        At the edge of the workspace both solutions are the same.

    Raises:
    ValueError
        If the target is outside the reachable workspace.
    """
    # Squared distance from the base to the target: r^2 = x^2 + y^2.
    # We never need r itself, only r^2, so we skip the square root.
    r_squared = x**2 + y**2

    # Law of cosines on the triangle (base, elbow, target) with sides
    # L1, L2 and r gives the cosine of the elbow angle theta2.
    c = (r_squared - L1**2 - L2**2) / (2 * L1 * L2)

    # A cosine must lie in [-1, 1]. If it doesn't, the triangle can't exist:
    #   c > 1  -> target too far   (r > L1 + L2)
    #   c < -1 -> target too close (r < |L1 - L2|)
    # The tiny tolerance 1e-9 lets points exactly on the edge through,
    # despite floating-point rounding (e.g. 1.0000000000000002).
    if abs(c) > 1 + 1e-9:
        raise ValueError(f"Target ({x}, {y}) is out of reach")

    # Clip c into [-1, 1] so np.arccos never gets a value like 1.0000000002
    # from rounding (it would return NaN = "not a number").
    c = np.clip(c, -1.0, 1.0)

    # arccos gives the positive angle; the negative one works too (the
    # elbow bent the other way). That +/- is why there are two solutions.
    theta2_options = (np.arccos(c), -np.arccos(c))

    solutions = []
    for theta2 in theta2_options:
        # Shoulder angle = direction to the target minus the angle that
        # link 2 adds relative to link 1. arctan2(y, x) uses the signs of
        # both inputs, so it returns the correct angle in all 4 quadrants
        # (plain arctan(y / x) can't tell (1, 1) from (-1, -1)).
        theta1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(theta2),
                                               L1 + L2 * np.cos(theta2))
        solutions.append((theta1, theta2))

    return solutions


# draw_arm takes the joint angles and shows a picture of the arm.
# It returns nothing; its job is the side effect of opening a plot window.
def draw_arm(theta1, theta2):
    """
    Draws the 2-link planar arm based on the given joint angles.

    Parameters:
    theta1 : float
        Angle of the first joint in radians.
    theta2 : float
        Angle of the second joint in radians.
    """
    # --- Calculate joint positions (3 points: base, elbow, hand) ---

    # Base (shoulder joint) is fixed at the origin. This line assigns two
    # variables at once: x0 = 0 and y0 = 0.
    x0, y0 = 0, 0

    # Elbow position = end of link 1. Same formula as the first half of fk.
    x1 = L1 * np.cos(theta1)
    y1 = L1 * np.sin(theta1)

    # Hand position: reuse fk instead of repeating the maths (DRY principle:
    # "Don't Repeat Yourself"). If the formula ever changes, there is only
    # one place to fix.
    x2, y2 = fk(theta1, theta2)

    # --- Plotting the arm ---

    # Create a new, empty figure (= window/canvas) to draw on.
    plt.figure()

    # Draw link 1 from base to elbow.
    #   [x0, x1] = list of x coordinates, [y0, y1] = list of y coordinates;
    #   matplotlib connects point (x0, y0) to point (x1, y1).
    #   'ro-' is a format string: r = red, o = circle marker at each point,
    #   - = solid line between the points.
    #   linewidth=5 makes the line thick so it looks like a robot link.
    plt.plot([x0, x1], [y0, y1], 'ro-', linewidth=5)

    # Draw link 2 from elbow to hand, same idea, b = blue.
    plt.plot([x1, x2], [y1, y2], 'bo-', linewidth=5)

    # Fix the visible x range. L1 + L2 = 1.8 is the arm's maximum reach, so
    # the arm always fits; the extra 0.5 is empty margin around it.
    # Without this, matplotlib would zoom to the arm and the view would
    # jump around for every new pose.
    plt.xlim(-L1 - L2 - 0.5, L1 + L2 + 0.5)

    # Same for the y range.
    plt.ylim(-L1 - L2 - 0.5, L1 + L2 + 0.5)

    # gca() = "get current axes" (the plot area inside the figure).
    # set_aspect('equal') makes 1 unit on x as long as 1 unit on y, so
    # angles and lengths look true (a 90 degree angle really looks 90).
    # adjustable='box' says: keep the axis limits, shrink the box instead.
    plt.gca().set_aspect('equal', adjustable='box')

    # Title text. f"..." is an f-string: values inside {} are filled in.
    # np.degrees converts radians back to degrees for humans.
    # :.2f formats the number with 2 decimal places.
    plt.title(f"Arm Configuration: θ1={np.degrees(theta1):.2f}°, θ2={np.degrees(theta2):.2f}°")

    # Draw grid lines, which makes it easy to read coordinates by eye.
    plt.grid()

    # Open the window and show everything drawn so far. The program pauses
    # here until you close the window.
    plt.show()


# __name__ is a special variable Python sets for every file:
#   - "__main__" when you run this file directly (python arm.py)
#   - "arm" when another file imports it (import arm), e.g. your tests.
# So this block only runs when you start arm.py yourself, and importing
# fk into tests later won't print things or open windows.
if __name__ == "__main__":
    # Sanity checks against values worked out on paper:
    print(fk(0, 0))                            # straight along x -> (1.8, 0)
    print(fk(np.radians(90), 0))               # straight up      -> (0, 1.8)
    print(fk(np.radians(45), np.radians(45)))  # -> (0.707, 1.507)
    print(fk(0, np.radians(90)))               # elbow bent 90    -> (1.0, 0.8)

    # Draw the arm with shoulder at 45 degrees and elbow at 30 degrees.
    # np.radians converts degrees -> radians, because our functions expect
    # radians.
    draw_arm(np.radians(45), np.radians(30))
