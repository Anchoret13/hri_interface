"""Phase 5 smoke test: ping the torch policy server with a fake DROID observation
and confirm it returns an action chunk. No Isaac Sim needed."""
import numpy as np
from openpi_client import websocket_client_policy
from openpi.policies.droid_policy import make_droid_example

client = websocket_client_policy.WebsocketClientPolicy("localhost", 8000)
print(">>> connected; server metadata:", client.get_server_metadata())

obs = make_droid_example()
obs["prompt"] = "put the cube in the bowl"
result = client.infer(obs)

print(">>> infer returned keys:", list(result.keys()))
act = np.asarray(result["actions"])
print(">>> actions shape:", act.shape, "dtype:", act.dtype)
print(">>> actions[0]:", np.round(act[0], 4) if act.ndim > 1 else np.round(act, 4))
print(">>> SMOKE CLIENT OK")
