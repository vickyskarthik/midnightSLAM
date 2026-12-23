# Live IMU viewer

Rotate the phone and two 3D phones on the laptop turn with it: Android's own fusion on the left, our filter
(raw gyro + accelerometer, `filter.js`) on the right. It checks a phone's IMU axes and gyro bias before a
recording. No build step, no dependencies, no trained models.

## Run it

1. Install [SensorServer](https://github.com/umer0586/SensorServer) on the Android phone (F-Droid or GitHub releases).
2. In its settings, set **Sampling Rate to 10000** (microseconds between samples, so 100 Hz). The default, 200000,
   is only 5 Hz.
3. Put the phone and laptop on the same Wi-Fi, or enable "Hotspot Option" and join the phone's hotspot.
4. Press Start in the app, open `index.html` in the laptop's browser, type the address the app shows, press **Connect**.
5. Keep the phone still for 2 seconds, then rotate it.

Open `index.html` from disk: a page served over https can't connect to the phone. **Align** sets both headings to
zero, **Restart filter** starts ours again, and **Demo motion** runs on simulated sensors without a phone.
The stream isn't encrypted or password-protected, so use a network you trust.

## The filter

An error-state Kalman filter with 6 error states: attitude (3) and gyro bias (3).

| Step | What it does |
|---|---|
| Predict | integrates the bias-corrected gyro; uncertainty grows with gyro noise and bias walk |
| Accelerometer | corrects tilt from the direction of gravity, trusted less while \|a\| has recently departed from g |
| Stationary | when the phone lies still, the gyro reading is its bias, including about the vertical |

There is no compass, so heading starts at zero and drifts slowly. The filter gives orientation only, not position.

## How good is it?

Tested **in simulation only** (100 Hz, gyro bias 1-1.4 °/s per axis, 60 s, worst of 5 noise seeds). It has not yet been
checked against ground truth on a real phone.

| Motion | Largest tilt error | Heading drift |
|---|---|---|
| Waving about all axes | 0.1° | 0.5° |
| Waving + walking bounce | 0.3° | 0.2° |
| Sideways gait, not used to choose settings | 0.6° | 0.8° |
| Waving, gyro alone | 24° | 4.3° |

The simulated noise is ideal: there is no axis misalignment, scale error or temperature drift, so expect a real phone
to do worse. Run the numbers with `node tests/imu_filter_check.js`; `tests/test_imu_viewer.py` checks them in CI.
The filter isn't used by the tracker yet.
