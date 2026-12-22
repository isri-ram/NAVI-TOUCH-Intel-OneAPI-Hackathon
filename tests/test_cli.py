from pathlib import Path

import cv2
import numpy as np
import pytest

from navi_touch.__main__ import main

PHOTO = Path(__file__).parent / "data" / "person.jpg"


def test_photo(tmp_path, capsys):
    output = tmp_path / "out.jpg"
    assert main([str(PHOTO), "--no-window", "--output", str(output)]) == 0
    assert capsys.readouterr().out == "Stop: person ahead\n"
    assert cv2.imread(str(output)).shape == cv2.imread(str(PHOTO)).shape


def test_calibration_makes_the_photo_match_its_distance(capsys):
    main([str(PHOTO), "--calibrate", "45"])
    flag, focal = capsys.readouterr().out.split()
    assert flag == "--focal"
    main([str(PHOTO), "--no-window", "--focal", focal])
    assert capsys.readouterr().out == "Nothing detected nearby\n"  # 45 inches is beyond the limit of 30


def test_video_reports_only_changes(tmp_path, capsys):
    source, output = tmp_path / "walk.mp4", tmp_path / "out.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (512, 512))
    for frame in [np.full((512, 512, 3), 127, np.uint8)] * 4 + [cv2.imread(str(PHOTO))] * 4:
        writer.write(frame)
    writer.release()
    assert main([str(source), "--no-window", "--output", str(output)]) == 0
    assert capsys.readouterr().out == "Nothing detected nearby\nStop: person ahead\n"
    assert int(cv2.VideoCapture(str(output)).get(cv2.CAP_PROP_FRAME_COUNT)) == 8


def test_errors_are_readable(capsys):
    assert main(["missing.mp4", "--no-window"]) == 1
    assert "Could not open camera or video missing.mp4" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--serial", "COM11"])
