# two-link-arm

A 2-link planar robot arm in plain Python (numpy + matplotlib): forward
kinematics, inverse kinematics with both elbow solutions, tests, and an
animation.

![The arm tracing a circle using inverse kinematics](assets/arm_circle.gif)

*The blue arm is the elbow-up IK solution, the grey arm the elbow-down
solution. Both put the hand on the same point. The dashed circles mark
the reachable workspace.*

## The arm

Two rigid links joined by rotating joints, moving in a plane:

- **Link 1** (length $L_1 = 1.0$) rotates around the base at the origin by angle $\theta_1$, measured from the x-axis.
- **Link 2** (length $L_2 = 0.8$) rotates around the elbow by angle $\theta_2$, measured **relative to link 1**.

## The maths

### Forward kinematics: angles → hand position

The elbow is at $(L_1\cos\theta_1,\ L_1\sin\theta_1)$. Link 2's absolute angle
is $\theta_1 + \theta_2$, because relative joint angles add up along the chain.
So the hand is at:

$$
x = L_1\cos\theta_1 + L_2\cos(\theta_1+\theta_2)
$$

$$
y = L_1\sin\theta_1 + L_2\sin(\theta_1+\theta_2)
$$

### Inverse kinematics: hand position → angles

Base, elbow and target form a triangle with sides $L_1$, $L_2$ and
$r = \sqrt{x^2+y^2}$.

**1. Elbow angle (law of cosines):**

$$
\cos\theta_2 = \frac{x^2 + y^2 - L_1^2 - L_2^2}{2L_1L_2}
\qquad\Rightarrow\qquad
\theta_2 = \pm\arccos(\cdot)
$$

The $\pm$ gives the two solutions: elbow up and elbow down.

**2. Shoulder angle:** the direction to the target, minus the angle link 2 adds:

$$
\theta_1 = \operatorname{atan2}(y,\ x) - \operatorname{atan2}\big(L_2\sin\theta_2,\ L_1 + L_2\cos\theta_2\big)
$$

`atan2` is used instead of `atan(y/x)` because it uses the signs of both
arguments and returns the correct angle in all four quadrants.

**3. Reachability:** a solution exists only if $|L_1 - L_2| \le r \le L_1 + L_2$,
which here means $0.2 \le r \le 1.8$. Outside that ring, $|\cos\theta_2| > 1$
and `ik()` raises a `ValueError`.

## Project structure

| File | What it does |
|---|---|
| `arm.py` | `fk(theta1, theta2)`, `ik(x, y)` and `draw_arm(theta1, theta2)` |
| `test_arm.py` | pytest tests: `fk(ik(x, y)) == (x, y)` across the workspace, both solutions, unreachable targets |
| `animate.py` | circle-tracing animation (and GIF export), mouse-follow mode |

## How to run

```bash
git clone https://github.com/Louisuhlenbruck/two-link-arm.git
cd two-link-arm
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python arm.py                 # print a few FK results and draw one pose
python -m pytest              # run the tests
python animate.py             # watch the arm trace a circle
python animate.py --mouse     # the arm follows your mouse
python animate.py --save      # regenerate assets/arm_circle.gif
```

## What I learned

- **Forward vs. inverse kinematics:** FK has exactly one answer and is just
  trigonometry. IK can have two answers or none, and you have to handle both cases.
- **Relative joint angles add up** along a kinematic chain. That's why link 2 uses $\theta_1 + \theta_2$.
- **Why `atan2` beats `atan`:** `atan` loses the quadrant information.
- **Floating-point care:** compare with `np.isclose`, and clip values before
  `arccos` so rounding (e.g. `1.0000000002`) doesn't produce `NaN`.
- **Testing a function with its inverse:** `fk(ik(p)) == p` is a simple,
  strong test that needs no hand-computed answers.
- **Tooling:** git, virtual environments, pytest, and matplotlib animations.

## Next ideas

- Joint limits (real motors can't spin freely), and choosing the solution closest to the current pose
- A 3-link arm, where IK has infinitely many solutions
- Jacobian-based IK and smooth trajectories between points

## References

- K. M. Lynch and F. C. Park, *Modern Robotics: Mechanics, Planning, and Control*, Cambridge University Press, 2017. Chapters 4 (forward kinematics) and 6 (inverse kinematics). [Free preprint](https://hades.mech.northwestern.edu/index.php/Modern_Robotics)
