import json, os, shutil, subprocess
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope='module')
def res():
    node = shutil.which('node')
    if not node: pytest.skip('node not installed')
    return json.loads(subprocess.run([node, os.path.join(HERE, 'imu_filter_check.js')], check=True,
                                     capture_output=True, text=True).stdout)


def test_still_phone_finds_tilt_and_bias(res):
    assert res['still']['tiltMax'] < 0.5 and res['still']['drift'] < 2 and res['still']['biasErr'] < 2e-3 and res['still']['still']


def test_rotation_follows_truth(res):
    assert res['waving']['tiltMax'] < 1 and res['waving']['drift'] < 5


def test_walking_acceleration_does_not_tilt_the_estimate(res):
    assert res['walking']['tiltMax'] < 4 and res['walking']['drift'] < 8


def test_filter_beats_gyro_alone(res):
    assert res['gyroOnly']['tiltMax'] > 5 * res['waving']['tiltMax']


def test_slow_steady_turn_is_not_taken_for_bias(res):
    assert res['slowTurn']['drift'] < 3 and not res['slowTurn']['still']


def test_bad_input(res):
    assert res['upsideDown'] < -0.99 and res['gapRestarts'] and res['afterGapUp'] > 0.99 and res['finite']
