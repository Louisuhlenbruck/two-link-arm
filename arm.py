import numpy as np
import matplotlib.pyplot as plt

L1 = 1.0  # length of link 1 (base -> elbow)
L2 = 0.8  # length of link 2 (elbow -> hand)


def fk(theta1, theta2):
    """
    Forward kinematics for a 2-link planar arm.

    Parameters:
    theta1 : float
        Angle of the first joint in radians, measured from the x-axis.
    theta2 : float
        Angle of the second joint in radians, measured relative to link 1.

    Returns:
    (x, y) : tuple
        The (x, y) position of the end effector.
    """
    # theta2 is relative to link 1, so link 2's absolute angle is theta1 + theta2.
    x = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2)
    y = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2)
    return (x, y)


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
    r_squared = x**2 + y**2

    # Law of cosines on the triangle (base, elbow, target) with sides L1, L2, r.
    c = (r_squared - L1**2 - L2**2) / (2 * L1 * L2)

    # |c| > 1 means no such triangle: the target is too far (r > L1 + L2)
    # or too close (r < |L1 - L2|). The small tolerance lets points exactly
    # on the boundary through despite floating-point rounding.
    if abs(c) > 1 + 1e-9:
        raise ValueError(f"Target ({x}, {y}) is out of reach")

    # Rounding can give e.g. 1.0000000002, for which arccos returns NaN.
    c = np.clip(c, -1.0, 1.0)

    # The elbow can bend either way: +/- arccos gives the two solutions.
    theta2_options = (np.arccos(c), -np.arccos(c))

    solutions = []
    for theta2 in theta2_options:
        # Direction to the target minus the angle link 2 adds at the base.
        # arctan2 keeps the quadrant; arctan(y / x) can't tell (1, 1) from (-1, -1).
        theta1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(theta2),
                                               L1 + L2 * np.cos(theta2))
        solutions.append((theta1, theta2))

    return solutions


def draw_arm(theta1, theta2):
    """
    Draw the 2-link planar arm for the given joint angles (radians).
    """
    x0, y0 = 0, 0
    x1 = L1 * np.cos(theta1)
    y1 = L1 * np.sin(theta1)
    x2, y2 = fk(theta1, theta2)

    plt.figure()
    plt.plot([x0, x1], [y0, y1], 'ro-', linewidth=5)  # link 1
    plt.plot([x1, x2], [y1, y2], 'bo-', linewidth=5)  # link 2

    # Fixed limits (max reach + margin) so the view doesn't jump between poses.
    plt.xlim(-L1 - L2 - 0.5, L1 + L2 + 0.5)
    plt.ylim(-L1 - L2 - 0.5, L1 + L2 + 0.5)
    plt.gca().set_aspect('equal', adjustable='box')

    plt.title(f"Arm Configuration: θ1={np.degrees(theta1):.2f}°, θ2={np.degrees(theta2):.2f}°")
    plt.grid()
    plt.show()


if __name__ == "__main__":
    print(fk(0, 0))                            # (1.8, 0)
    print(fk(np.radians(90), 0))               # (0, 1.8)
    print(fk(np.radians(45), np.radians(45)))  # (0.707, 1.507)
    print(fk(0, np.radians(90)))               # (1.0, 0.8)

    draw_arm(np.radians(45), np.radians(30))
