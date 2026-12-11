"""The notebook assistant's Jupyter side (processor/agent_extension.py): the
kernel bridge, cost figures, error words and where it loads. Needs
jupyter_server (the image has it; CI runs without it, and skips these)."""

import asyncio
import unittest
from types import SimpleNamespace

try:
    import jupyter_server  # noqa: F401

    from processor import agent_extension as ext
    from processor.agent import Refused
except ImportError:  # CI: no image packages
    ext = None


def run(coro):
    return asyncio.run(coro)


class FakeClient:
    """An async kernel client that answers from a script of iopub messages
    (and one shell reply), keeping what it was asked to run."""

    def __init__(self, iopub, reply=None):
        self.iopub = list(iopub)
        self.reply = reply or {"status": "ok"}
        self.executed = []
        self.started = self.stopped = False

    def start_channels(self):
        self.started = True

    def stop_channels(self):
        self.stopped = True

    async def wait_for_ready(self, timeout):
        return None

    def execute(self, code, **kwargs):
        self.executed.append((code, kwargs))
        return "ours"

    async def get_iopub_msg(self, timeout):
        if not self.iopub:
            await asyncio.sleep(min(timeout, 0.05))
            raise TimeoutError()
        return self.iopub.pop(0)

    async def get_shell_msg(self, timeout):
        return {"parent_header": {"msg_id": "ours"}, "content": self.reply}


class FakeManager:
    def __init__(self, client, state="idle"):
        self._client = client
        self.execution_state = state
        self.interrupted = 0

    def client(self):
        return self._client

    async def interrupt_kernel(self):
        self.interrupted += 1


def msg(kind, content, parent="ours"):
    return {"msg_type": kind, "content": content, "parent_header": {"msg_id": parent}}


@unittest.skipIf(ext is None, "needs jupyter_server")
class BridgeTest(unittest.TestCase):
    def test_gathers_only_its_own_output(self):
        client = FakeClient(
            [
                msg("stream", {"name": "stdout", "text": "the user's\n"}, parent="theirs"),
                msg("status", {"execution_state": "busy"}),
                msg("stream", {"name": "stdout", "text": "a"}),
                msg("stream", {"name": "stdout", "text": "b\n"}),
                msg("display_data", {"data": {"text/plain": "<Figure>"}, "metadata": {}}),
                msg("status", {"execution_state": "idle"}, parent="theirs"),
                msg("status", {"execution_state": "idle"}),
            ]
        )
        out = run(ext.KernelBridge(FakeManager(client)).execute("x", silent=False, timeout=5))
        self.assertEqual(out.outputs[0], {"output_type": "stream", "name": "stdout", "text": "ab\n"})
        self.assertEqual(out.outputs[1]["output_type"], "display_data")
        self.assertIsNone(out.error)

    def test_a_silent_runs_error_comes_from_its_reply(self):
        client = FakeClient(
            [msg("status", {"execution_state": "busy"}), msg("status", {"execution_state": "idle"})],
            reply={"status": "error", "ename": "KeyError", "evalue": "'tme'", "traceback": []},
        )
        out = run(ext.KernelBridge(FakeManager(client)).execute("x", silent=True, timeout=5))
        self.assertEqual(out.error["ename"], "KeyError")
        self.assertEqual(out.outputs[-1]["output_type"], "error")

    def test_a_timeout_interrupts_only_its_own_code(self):
        # Queued behind something else (never started): no interrupt.
        km = FakeManager(FakeClient([]))
        out = run(ext.KernelBridge(km).execute("x", silent=True, timeout=0.2))
        self.assertTrue(out.timed_out)
        self.assertEqual(km.interrupted, 0)
        # Started, then ran too long: interrupted.
        km = FakeManager(FakeClient([msg("status", {"execution_state": "busy"})]))
        run(ext.KernelBridge(km).execute("x", silent=True, timeout=0.2))
        self.assertEqual(km.interrupted, 1)

    def test_refuses_while_the_users_cell_runs(self):
        client = FakeClient([])
        with self.assertRaisesRegex(Refused, "running a cell"):
            run(ext.KernelBridge(FakeManager(client, state="busy")).execute("x", silent=True, timeout=5))
        self.assertEqual(client.executed, [])

    def test_one_connection_kept(self):
        client = FakeClient([msg("status", {"execution_state": "idle"})] * 2)
        bridge = ext.KernelBridge(FakeManager(client))
        run(bridge.execute("a", silent=True, timeout=5))
        run(bridge.execute("b", silent=True, timeout=5))
        self.assertFalse(client.stopped)
        bridge.close()
        self.assertTrue(client.stopped)


@unittest.skipIf(ext is None, "needs jupyter_server")
class FiguresTest(unittest.TestCase):
    def test_a_requests_cost_and_the_runs(self):
        event = ext.budget_event({"executionUsedUsd": 0.5}, {"executionUsedUsd": 0.53, "executionBudgetUsd": 2.0, "budgetPeriod": "daily"})
        self.assertEqual((event["requestUsd"], event["runUsedUsd"], event["runBudgetUsd"]), (0.03, 0.53, 2.0))
        self.assertNotIn("requestUsd", ext.budget_event(None, {"executionUsedUsd": 0.53}))
        self.assertIsNone(ext.budget_event({}, None))

    def test_the_governors_errors_in_words(self):
        e = SimpleNamespace(status_code=429, body={"error": {"message": "Throttled"}})
        self.assertEqual(ext._governor_message(e), "Throttled")
        flat = SimpleNamespace(status_code=403, body={"error": "model_not_allowed", "message": "Model X is not allowed"})
        self.assertEqual(ext._governor_message(flat), "Model X is not allowed")
        self.assertEqual(ext._governor_message(SimpleNamespace(status_code=429, body=None)), "The assistant's model is busy: try again in a moment.")
        self.assertEqual(ext._governor_message(Exception("boom")), "The assistant couldn't reach its model.")


@unittest.skipIf(ext is None, "needs jupyter_server")
class BudgetTest(unittest.TestCase):
    def test_used_up_before_asking(self):
        self.assertIsNone(ext.budget_used_up({"periodBudgetUsd": 5, "periodUsedUsd": 4.99}))
        self.assertEqual(ext.budget_used_up({"periodBudgetUsd": 5, "periodUsedUsd": 5.0, "budgetPeriod": "daily"}), {"scope": "node", "limit": 5, "period": "daily"})
        self.assertEqual(ext.budget_used_up({"executionBudgetUsd": 2, "executionUsedUsd": 2.1, "periodBudgetUsd": 5, "periodUsedUsd": 1})["scope"], "run")
        self.assertIsNone(ext.budget_used_up(None))

    def test_the_governors_refusal_is_recognised(self):
        node = SimpleNamespace(status_code=402, body={"error": "budget_exceeded", "message": "Daily LLM budget of $5.00 exceeded (used: $5.0012, estimated: $0.0300)",
                                                      "budgetRemaining": {"budgetPeriod": "daily", "periodBudgetUsd": 5.0}})
        self.assertEqual(ext.budget_refusal(node), {"scope": "node", "limit": 5.0, "period": "daily"})
        run = SimpleNamespace(status_code=402, body={"error": "budget_exceeded", "message": "Execution LLM budget of $2.00 exceeded", "budgetRemaining": {"executionBudgetUsd": 2.0}})
        self.assertEqual(ext.budget_refusal(run)["scope"], "run")
        self.assertIsNone(ext.budget_refusal(SimpleNamespace(status_code=403, body={"error": "model_not_allowed"})))
        self.assertIsNone(ext.budget_refusal(Exception("boom")))

    def test_in_words(self):
        node = {"scope": "node", "limit": 5.0, "period": "daily"}
        self.assertEqual(ext.budget_words(node, partial=False, runs=0),
                         "This compute node's AI budget for today ($5.00) is used up. It resets tomorrow; the node's owner can raise it in the node's settings.")
        self.assertTrue(ext.budget_words(node, partial=True, runs=0).endswith("It stopped before proposing code."))
        self.assertTrue(ext.budget_words(node, partial=True, runs=2).endswith("; the 2 runs it made stay in your kernel."))
        self.assertTrue(ext.budget_words(node, partial=True, runs=1).endswith("; the run it made stays in your kernel."))
        self.assertEqual(ext.budget_words({"scope": "run", "limit": 2.0}, partial=False, runs=0),
                         "This run's AI budget ($2.00) is used up: start a new notebook to use the assistant again.")

    def test_the_kernels_language(self):
        self.assertEqual([ext._language(k) for k in ("R 4.4.1", "ir", "Python 3.12", "")], ["r", "r", "python", "python"])


@unittest.skipIf(ext is None, "needs jupyter_server")
class LoadTest(unittest.TestCase):
    def test_only_on_a_server_only_the_sidecar_reaches(self):
        added = []
        app = SimpleNamespace(ip="0.0.0.0", web_app=SimpleNamespace(settings={"base_url": "/"}, add_handlers=lambda *a: added.append(a)))
        ext._load_jupyter_server_extension(app)
        self.assertEqual(added, [])
        app.ip = "127.0.0.1"
        ext._load_jupyter_server_extension(app)
        self.assertEqual(len(added), 1)


if __name__ == "__main__":
    unittest.main()
