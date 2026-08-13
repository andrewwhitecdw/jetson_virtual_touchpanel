import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pub', 'trtpose_handpose'))

import pub_hand_msg_thread as pubmod


class _MockPreprocess:
    def find_distance(self, joints):
        return [0.0] * len(joints)


class _MockClf:
    def predict(self, data):
        return [1]


def test_create_json_does_not_mutate_templates(monkeypatch):
    monkeypatch.setattr(pubmod, 'preprocessdata', _MockPreprocess())
    monkeypatch.setattr(pubmod, 'clf', _MockClf())
    monkeypatch.setattr(pubmod, 'gesture_type', ['gesture_a', 'gesture_b'])

    json_pose = {'objects': [], 'gesture': ''}
    json_hand = {'keypoints': [{'x': 0, 'y': 0}, {'x': 0, 'y': 0}]}
    joints = [[1.0, 2.0], [3.0, 4.0]]

    original_pose = copy.deepcopy(json_pose)
    original_hand = copy.deepcopy(json_hand)

    msg = pubmod.create_json(joints, json_pose, json_hand)

    # Templates must remain unchanged
    assert json_pose == original_pose
    assert json_hand == original_hand
    # Returned message must contain the new joint data
