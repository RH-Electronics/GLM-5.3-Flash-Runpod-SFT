"""No API key or network traffic. Simulate the RunPod lifecycle."""

from datetime import datetime, timedelta, timezone
from unittest.mock import call, patch

import guard


def test():
    guard.POD = "test"
    now = datetime.now(timezone.utc)
    current = {"id": "test", "actions": ["stop"], "stopAt": None}

    def respond(method, suffix="", obj=None):
        if method == "PATCH":
            assert set(obj) == {"stopAt"}
            return dict(current, **obj)
        return current

    with patch("guard.api", side_effect=respond) as api, patch("builtins.print"):
        assert 595 < guard.arm(10) <= 600
        assert api.call_count == 2
        current["stopAt"] = (now + timedelta(minutes=6)).isoformat()
        assert 355 < guard.arm(10) <= 360 and api.call_count == 3
        current["actions"] = []
        try:
            guard.arm(10)
        except RuntimeError:
            pass
        else:
            raise AssertionError("unsupported stop was not rejected")
        guard.stop()
        assert api.call_args == call("POST", "/action", {"action": "stop"})
    print("Mock server timer, earlier deadline and stop tests passed")


if __name__ == "__main__":
    test()
