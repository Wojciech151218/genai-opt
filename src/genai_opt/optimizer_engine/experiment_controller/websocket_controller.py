import asyncio
from typing import Any

import websockets
from pydantic import BaseModel, ValidationError

from genai_opt.optimizer_engine.engine_state import IterationPhase
from genai_opt.optimizer_engine.experiment_controller.experiment_controller import ExperimentController
from genai_opt.optimizer_engine.experiment_controller.websocket_protocol import (
    ClientCommandMessage,
    ServerIterationMessage,
    ServerOperationMessage,
    ServerStatusMessage,
)
from genai_opt.optimizer_engine.iteration_metadata import IterationMetadata
from genai_opt.optimizer_engine.operation import Operation
from genai_opt.optimizer_engine.serialization import serialize_value


class WebSocketExperimentController(ExperimentController):
    """Experiment controller that provides two-way WebSocket communication.

    Broadcasts iteration and operation states to connected UI clients,
    and listens for 'pause' / 'resume' commands to steer the experiment.
    """

    def __init__(self, host: str = "localhost", port: int = 8765):
        super().__init__()
        self.host = host
        self.port = port
        self._clients: set[Any] = set()
        self._server = None
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._last_iteration_message: ServerIterationMessage | None = None

    def pause(self) -> None:
        super().pause()
        self._resume_event.clear()

    def resume(self) -> None:
        super().resume()
        self._resume_event.set()

    async def setup(self) -> None:
        """Initialize the WebSocket server."""
        self._server = await websockets.serve(self._handler, self.host, self.port)

    async def teardown(self) -> None:
        """Shutdown the WebSocket server."""
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _handler(self, websocket: Any) -> None:
        self._clients.add(websocket)
        try:
            if self._last_iteration_message is not None:
                await websocket.send(self._last_iteration_message.model_dump_json())
            async for message in websocket:
                try:
                    data = ClientCommandMessage.model_validate_json(message)
                    if data.command == "pause":
                        self.pause()
                        await self._broadcast(ServerStatusMessage(status="paused"))
                    elif data.command == "resume":
                        self.resume()
                        await self._broadcast(ServerStatusMessage(status="running"))
                except ValidationError:
                    pass
        finally:
            self._clients.remove(websocket)

    async def _broadcast(self, message: BaseModel) -> None:
        if not self._clients:
            return
        msg = message.model_dump_json()
        await asyncio.gather(*(client.send(msg) for client in self._clients), return_exceptions=True)

    async def _wait_if_paused(self) -> None:
        if self.is_paused():
            await self._resume_event.wait()

    @staticmethod
    def _serialize_phenotype(phenotype: Any) -> Any:
        data = serialize_value(phenotype)
        if isinstance(data, dict) and "llm" in data and "system_prompt" in data:
            return {k: v for k, v in data.items() if k != "llm"}
        return data

    async def control_iteration(self, iteration_metadata: IterationMetadata) -> None:
        population_json = [
            {
                "id": state.genome_id or f"genome_{idx + 1}",
                "parent_ids": state.parent_ids,
                "operator_name": state.operator_name,
                "generation_created": state.generation_created,
                "status": state.evaluation_status,
                "pruned": state.pruned,
                "phenotype": self._serialize_phenotype(state.phenotype),
                "fitness": state.fitness,
                "invocation": serialize_value(state.invocation),
            }
            for idx, state in enumerate(iteration_metadata.phenotype_states)
        ]
        msg = ServerIterationMessage(
            iteration=iteration_metadata.iteration,
            phase=iteration_metadata.phase.value if iteration_metadata.phase else "UNKNOWN",
            population_size=len(iteration_metadata.phenotype_states),
            population_json=population_json,
            report=iteration_metadata.report_fields(),
        )
        self._last_iteration_message = msg
        await self._broadcast(msg)
        await self._wait_if_paused()

    async def control_operation(self, iteration: int, phase: IterationPhase, operation: Operation) -> None:
        await self._broadcast(
            ServerOperationMessage(
                iteration=iteration,
                phase=phase.value,
                operation_kind=operation.kind,
                operation_id=str(operation.id),
                calls=len(operation.provider_calls),
                duration=operation.duration_seconds,
            )
        )
        await self._wait_if_paused()
