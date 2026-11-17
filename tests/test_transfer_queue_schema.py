# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The TransferQueue Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# The fixed _ORIGINAL_NOTIFY source fixture below is copied from
# TransferQueue0.1.9 transfer_queue/storage/managers/base.py, under the
# above original Apache-2.0 notice. Other code is this adapter HOST harness.

"""HOST-only private notification contracts, using a fixed original source fixture.

No framework/tensor import, actual TQ networking or GPU execution. The real TQ
serializer/CUDA DTO gate is separate and must run on58 with normal packages.
"""
import asyncio
from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
import pickle
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest import mock

_ORIGINAL_NOTIFY = '    async def notify_data_update(\n        self,\n        partition_id: str,\n        global_indexes: list[int],\n        field_schema: dict[str, dict[str, Any]],\n        custom_backend_meta: dict[int, dict[str, Any]] | None = None,\n    ) -> None:\n        """\n        Notify controller that new data is ready.\n\n        Args:\n            partition_id: Current data partition id.\n            global_indexes: Data update related global_indexes.\n            field_schema: Columnar field schema {field_name: {dtype, shape, is_nested, ...}}.\n            custom_backend_meta: Per-field custom_meta for each sample, in {global_index: {field: custom_meta}} format.\n        """\n\n        if not self.controller_info:\n            logger.warning(f"No controller connected for storage manager {self.storage_manager_id}")\n            return\n\n        normalized_field_schema = {}\n        for field_name, field in field_schema.items():\n            field_copy = field.copy()\n            per_sample_shapes = field_copy.get("per_sample_shapes", None)\n            if isinstance(per_sample_shapes, list | tuple):\n                if len(per_sample_shapes) != len(global_indexes):\n                    raise ValueError(\n                        f"per_sample_shapes length ({len(per_sample_shapes)}) does not match "\n                        f"number of global_indexes ({len(global_indexes)}) for field \'{field_name}\'. "\n                    )\n                field_copy["per_sample_shapes"] = {\n                    global_indexes[i]: per_sample_shapes[i] for i in range(len(global_indexes))\n                }\n            normalized_field_schema[field_name] = field_copy\n\n        request_msg = ZMQMessage.create(\n            request_type=ZMQRequestType.NOTIFY_DATA_UPDATE,  # type: ignore[arg-type]\n            sender_id=self.storage_manager_id,\n            body={\n                "partition_id": partition_id,\n                "global_indexes": global_indexes,\n                "field_schema": normalized_field_schema,\n                "custom_backend_meta": custom_backend_meta,\n            },\n        ).serialize()\n\n        thread_future = asyncio.run_coroutine_threadsafe(\n            self._notify_and_wait(request_msg),\n            self._notify_loop,\n        )\n        await asyncio.wrap_future(thread_future)\n'
_ORIGINAL_BASE = '# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.\n# Copyright 2025 The TransferQueue Team\n#\n# Licensed under the Apache License, Version 2.0 (the "License");\n# you may not use this file except in compliance with the License.\n# You may obtain a copy of the License at\n#\n#     http://www.apache.org/licenses/LICENSE-2.0\n#\n# Unless required by applicable law or agreed to in writing, software\n# distributed under the License is distributed on an "AS IS" BASIS,\n# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n# See the License for the specific language governing permissions and\n# limitations under the License.\n\nimport asyncio\nimport itertools\nimport os\nimport threading\nimport time\nimport weakref\nfrom abc import ABC, abstractmethod\nfrom concurrent.futures import ThreadPoolExecutor\nfrom typing import Any, Callable\nfrom uuid import uuid4\n\nimport ray\nimport torch\nimport zmq\nimport zmq.asyncio\nfrom omegaconf import DictConfig\nfrom tensordict import NonTensorStack, TensorDict\nfrom torch import Tensor\n\nfrom transfer_queue.metadata import BatchMeta, extract_field_schema\nfrom transfer_queue.storage.clients.base import StorageClientFactory\nfrom transfer_queue.utils.logging_utils import get_logger\nfrom transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType, ZMQServerInfo, create_zmq_socket\n\nlogger = get_logger(__name__)\n\n# ZMQ timeouts (in seconds) and retry configurations\nTQ_STORAGE_POLLER_TIMEOUT = int(os.environ.get("TQ_STORAGE_POLLER_TIMEOUT", 5))\nTQ_STORAGE_HANDSHAKE_TIMEOUT = int(os.environ.get("TQ_STORAGE_HANDSHAKE_TIMEOUT", 30))\nTQ_STORAGE_HANDSHAKE_RETRY_INTERVAL = int(os.environ.get("TQ_STORAGE_HANDSHAKE_RETRY_INTERVAL", 1))\nTQ_STORAGE_HANDSHAKE_MAX_RETRIES = int(os.environ.get("TQ_STORAGE_HANDSHAKE_MAX_RETRIES", 3))\nTQ_DATA_UPDATE_RESPONSE_TIMEOUT = int(os.environ.get("TQ_DATA_UPDATE_RESPONSE_TIMEOUT", 30))\n\n\ndef _run_notify_loop(notify_loop: asyncio.AbstractEventLoop) -> None:\n    asyncio.set_event_loop(notify_loop)\n    try:\n        notify_loop.run_forever()\n    finally:\n        notify_loop.close()\n\n\nLIMIT_THREADS_PER_MANAGER_IN_DRIVER = 8\nLIMIT_THREADS_PER_MANAGER_IN_RAY_ACTOR = 4\n\n\nclass StorageManager(ABC):\n    """Base class for storage layer. It defines the interface for data operations and\n    generally provides handshake & notification capabilities."""\n\n    def __init__(self, controller_info: ZMQServerInfo, config: DictConfig):\n        self.storage_manager_id = f"TQ_STORAGE_{uuid4().hex[:8]}"\n        self.config = config\n        self.controller_info = controller_info\n\n        # Handshake socket is sync (used only during initialization)\n        self.controller_handshake_socket: zmq.Socket | None = None\n\n        self.zmq_context = zmq.asyncio.Context()\n        self._connect_to_controller()\n\n        # Dedicated asyncio loop for ZMQ notify traffic, isolated from the caller\'s loop\n        self._notify_loop = asyncio.new_event_loop()\n        self._notify_thread = threading.Thread(\n            target=_run_notify_loop,\n            args=(self._notify_loop,),\n            daemon=True,\n            name=f"{self.storage_manager_id}-notify_data_status_loop",\n        )\n        self._notify_thread.start()\n\n    def _connect_to_controller(self) -> None:\n        """Initialize ZMQ sockets between storage unit and controller for handshake."""\n        if not isinstance(self.controller_info, ZMQServerInfo):\n            raise ValueError(f"controller_info should be ZMQServerInfo, but got {type(self.controller_info)}")\n\n        try:\n            # Create a synchronous context for handshake (blocking operation)\n            sync_zmq_context = zmq.Context()\n\n            # create zmq socket for handshake (sync, for initial connection)\n            self.controller_handshake_socket = create_zmq_socket(\n                ctx=sync_zmq_context,\n                socket_type=zmq.DEALER,\n                ip=self.controller_info.ip,\n                identity=f"{self.storage_manager_id}-controller_handshake_socket-{uuid4().hex[:8]}".encode(),\n            )\n\n            # do handshake with controller using sync socket\n            self._do_handshake_with_controller()\n\n            # close the sync handshake socket and context after handshake\n            if self.controller_handshake_socket and not self.controller_handshake_socket.closed:\n                self.controller_handshake_socket.close(linger=0)\n                self.controller_handshake_socket = None\n            sync_zmq_context.term()\n\n        except Exception as e:\n            logger.error(f"Failed to connect to controller: {e}")\n            raise\n\n    def _do_handshake_with_controller(self) -> None:\n        """Handshake with controller to establish connection with retransmission mechanism."""\n        is_connected: bool = False\n        pending_connection: bool = True\n        handshake_retries: int = 0\n\n        # Create zmq poller for handshake confirmation between controller and storage manager\n        poller = zmq.Poller()\n\n        assert self.controller_handshake_socket is not None, "controller_handshake_socket is not properly initialized"\n        self.controller_handshake_socket.connect(self.controller_info.to_addr("handshake_socket"))\n        logger.debug(\n            f"[{self.storage_manager_id}]: Handshake connection from storage manager id #{self.storage_manager_id} "\n            f"to controller id #{self.controller_info.id} establish successfully."\n        )\n        poller.register(self.controller_handshake_socket, zmq.POLLIN)\n\n        self._send_handshake_requests()\n\n        start_time = time.time()\n        last_retry_time = time.time()\n\n        while (\n            not is_connected  # Only one controller to connect to\n            and time.time() - start_time < TQ_STORAGE_HANDSHAKE_TIMEOUT\n        ):\n            current_time = time.time()\n            if pending_connection:\n                if (\n                    current_time - last_retry_time >= TQ_STORAGE_HANDSHAKE_RETRY_INTERVAL\n                    and handshake_retries < TQ_STORAGE_HANDSHAKE_MAX_RETRIES\n                ):\n                    logger.warning(\n                        f"[{self.storage_manager_id}]: Retransmitting handshake "\n                        f"to controller {self.controller_info.id}, "\n                        f"attempt {handshake_retries + 1}/{TQ_STORAGE_HANDSHAKE_MAX_RETRIES}"\n                    )\n                    self._send_handshake_requests()\n                    last_retry_time = current_time\n                    handshake_retries += 1\n                elif handshake_retries >= TQ_STORAGE_HANDSHAKE_MAX_RETRIES:\n                    raise TimeoutError(\n                        f"[{self.storage_manager_id}]: Handshake with controller {self.controller_info.id} "\n                        f"({self.controller_info.ip}) failed after "\n                        f"{TQ_STORAGE_HANDSHAKE_MAX_RETRIES} attempts."\n                    )\n\n            # Use shorter poll timeout for more responsive retry timing\n            # while maintaining overall handshake timeout behavior\n            poll_timeout = min(TQ_STORAGE_POLLER_TIMEOUT * 1000, 500)  # Max 500ms\n            socks = dict(poller.poll(poll_timeout))\n\n            if (socks.get(self.controller_handshake_socket, 0) & zmq.POLLIN) and pending_connection:\n                try:\n                    response_msg = ZMQMessage.deserialize(self.controller_handshake_socket.recv_multipart(copy=False))\n\n                    if response_msg.request_type == ZMQRequestType.HANDSHAKE_ACK:\n                        is_connected = True\n                        pending_connection = False\n                        logger.debug(\n                            f"[{self.storage_manager_id}]: Get handshake ACK response from "\n                            f"controller id #{str(response_msg.sender_id)} to storage manager id "\n                            f"#{self.storage_manager_id} successfully."\n                        )\n                except Exception as e:\n                    logger.warning(\n                        f"[{self.storage_manager_id}]: Error receiving handshake "\n                        f"response from {self.controller_info.id}: {e}"\n                    )\n\n    def _send_handshake_requests(self) -> None:\n        """Send handshake request to controller."""\n        assert self.controller_handshake_socket is not None, "controller_handshake_socket is not properly initialized"\n        request_msg = ZMQMessage.create(\n            request_type=ZMQRequestType.HANDSHAKE,  # type: ignore[arg-type]\n            sender_id=self.storage_manager_id,\n            body={\n                "storage_manager_id": self.storage_manager_id,\n                "storage_manager_type": self.__class__.__name__,\n            },\n        ).serialize()\n        self.controller_handshake_socket.send_multipart(request_msg)\n        logger.debug(\n            f"[{self.storage_manager_id}]: Send handshake request from storage manager id "\n            f"{self.storage_manager_id} to controller id #{self.controller_info.id} successfully."\n        )\n\n    async def notify_data_update(\n        self,\n        partition_id: str,\n        global_indexes: list[int],\n        field_schema: dict[str, dict[str, Any]],\n        custom_backend_meta: dict[int, dict[str, Any]] | None = None,\n    ) -> None:\n        """\n        Notify controller that new data is ready.\n\n        Args:\n            partition_id: Current data partition id.\n            global_indexes: Data update related global_indexes.\n            field_schema: Columnar field schema {field_name: {dtype, shape, is_nested, ...}}.\n            custom_backend_meta: Per-field custom_meta for each sample, in {global_index: {field: custom_meta}} format.\n        """\n\n        if not self.controller_info:\n            logger.warning(f"No controller connected for storage manager {self.storage_manager_id}")\n            return\n\n        normalized_field_schema = {}\n        for field_name, field in field_schema.items():\n            field_copy = field.copy()\n            per_sample_shapes = field_copy.get("per_sample_shapes", None)\n            if isinstance(per_sample_shapes, list | tuple):\n                if len(per_sample_shapes) != len(global_indexes):\n                    raise ValueError(\n                        f"per_sample_shapes length ({len(per_sample_shapes)}) does not match "\n                        f"number of global_indexes ({len(global_indexes)}) for field \'{field_name}\'. "\n                    )\n                field_copy["per_sample_shapes"] = {\n                    global_indexes[i]: per_sample_shapes[i] for i in range(len(global_indexes))\n                }\n            normalized_field_schema[field_name] = field_copy\n\n        request_msg = ZMQMessage.create(\n            request_type=ZMQRequestType.NOTIFY_DATA_UPDATE,  # type: ignore[arg-type]\n            sender_id=self.storage_manager_id,\n            body={\n                "partition_id": partition_id,\n                "global_indexes": global_indexes,\n                "field_schema": normalized_field_schema,\n                "custom_backend_meta": custom_backend_meta,\n            },\n        ).serialize()\n\n        thread_future = asyncio.run_coroutine_threadsafe(\n            self._notify_and_wait(request_msg),\n            self._notify_loop,\n        )\n        await asyncio.wrap_future(thread_future)\n\n    async def _notify_and_wait(self, request_msg: list) -> None:\n        """Send a data status notification to the controller and block until ACK is received."""\n        identity = f"{self.storage_manager_id}-notify-{uuid4().hex[:8]}".encode()\n        sock = create_zmq_socket(\n            ctx=self.zmq_context, socket_type=zmq.DEALER, ip=self.controller_info.ip, identity=identity\n        )\n        sock.setsockopt(zmq.LINGER, 0)\n        sock.connect(self.controller_info.to_addr("request_handle_socket"))\n\n        try:\n            await sock.send_multipart(request_msg)\n            logger.debug(\n                f"[{self.storage_manager_id}]: Sent data status update request "\n                f"to controller id #{self.controller_info.id} successfully."\n            )\n\n            response_received = False\n            timeout = TQ_DATA_UPDATE_RESPONSE_TIMEOUT\n\n            while not response_received and timeout > 0:\n                try:\n                    poll_interval = min(TQ_STORAGE_POLLER_TIMEOUT, timeout)\n                    messages = await asyncio.wait_for(\n                        sock.recv_multipart(copy=False),\n                        timeout=poll_interval,\n                    )\n                    response_msg = ZMQMessage.deserialize(messages)\n\n                    if response_msg.request_type == ZMQRequestType.NOTIFY_DATA_UPDATE_ACK:  # type: ignore[arg-type]\n                        response_received = True\n                        logger.debug(\n                            f"[{self.storage_manager_id}]: Get data status update ACK response "\n                            f"from controller id #{response_msg.sender_id} successfully."\n                        )\n                        break\n                except asyncio.TimeoutError:\n                    timeout -= poll_interval\n                except Exception as e:\n                    logger.warning(f"[{self.storage_manager_id}]: Error receiving response: {e}")\n                    break\n\n            if not response_received:\n                logger.error(\n                    f"[{self.storage_manager_id}]: Timeout waiting for data status update ACK "\n                    f"from controller after {TQ_DATA_UPDATE_RESPONSE_TIMEOUT}s."\n                )\n        finally:\n            try:\n                if not sock.closed:\n                    sock.close(linger=0)\n            except Exception:\n                pass\n\n    @abstractmethod\n    async def put_data(\n        self, data: TensorDict, metadata: BatchMeta, data_parser: Callable[[Any], Any] | None = None\n    ) -> None:\n        """\n        Put data into the storage backend.\n\n        Args:\n            data: Data to be put into the storage.\n            metadata: BatchMeta of the corresponding data.\n            data_parser: Optional callable to parse reference data (e.g., URLs) into real\n                         content. The input is a plain dict (not TensorDict) mapping\n                         field_name -> batched values. For a regular tensor column the\n                         value is a batched tensor; for nested tensors (jagged or strided)\n                         and NonTensorStack columns the values are extracted into a list.\n                         It must modify values in-place based on the original keys; do not\n                         add or remove keys. The number of elements per column must also\n                         remain unchanged. Do not change the inner order of values within\n                         each column. Only supported by SimpleStorage backend.\n        """\n        raise NotImplementedError("Subclasses must implement put_data")\n\n    @abstractmethod\n    async def get_data(self, metadata: BatchMeta) -> TensorDict:\n        """\n        Get data from the storage backend.\n\n        Args:\n            metadata: BatchMeta of the data to be retrieved from the storage.\n\n        Returns:\n            TensorDict containing the data retrieved from the storage.\n        """\n        raise NotImplementedError("Subclasses must implement get_data")\n\n    @abstractmethod\n    async def clear_data(self, metadata: BatchMeta) -> None:\n        """\n        Clear data from the storage backend.\n\n        Args:\n            metadata: BatchMeta of the data to be cleared from the storage.\n        """\n        raise NotImplementedError("Subclasses must implement clear_data")\n\n    async def save_checkpoint(self, checkpoint_dir: str) -> None:\n        """Save storage state into checkpoint_dir.\n\n        The implementation is backend-specific: each backend decides what to\n        persist and how to lay out files within checkpoint_dir.\n\n        Raises:\n            NotImplementedError: If this storage backend does not support checkpoint.\n        """\n        raise NotImplementedError(f"{self.__class__.__name__} does not support checkpoint")\n\n    async def load_checkpoint(self, checkpoint_dir: str) -> None:\n        """Restore storage state from checkpoint_dir.\n\n        Raises:\n            NotImplementedError: If this storage backend does not support checkpoint.\n        """\n        raise NotImplementedError(f"{self.__class__.__name__} does not support checkpoint")\n\n    def close(self) -> None:\n        """Close all ZMQ sockets/contexts and stop the notify loop."""\n\n        if self.controller_handshake_socket:\n            try:\n                if not self.controller_handshake_socket.closed:\n                    self.controller_handshake_socket.close(linger=0)\n            except Exception as e:\n                logger.error(f"[{self.storage_manager_id}]: Error closing controller_handshake_socket: {str(e)}")\n\n        if hasattr(self, "_notify_loop") and self._notify_loop.is_running():\n            self._notify_loop.call_soon_threadsafe(self._notify_loop.stop)\n\n        if hasattr(self, "_notify_thread") and self._notify_thread is not None:\n            self._notify_thread.join(timeout=5.0)\n            if self._notify_thread.is_alive():\n                logger.warning(f"[{self.storage_manager_id}]: Notify ZMQ thread did not stop within 5 second timeout.")\n            else:\n                logger.debug(f"[{self.storage_manager_id}]: Notify ZMQ thread shut down.")\n\n        self.zmq_context.term()\n\n    def __del__(self):\n        """Destructor to ensure resources are cleaned up."""\n        try:\n            self.close()\n        except Exception as e:\n            logger.error(f"[{self.storage_manager_id}]: Exception during __del__: {str(e)}")\n\n\nclass StorageManagerFactory:\n    """Factory that creates a StorageManager instance."""\n\n    _registry: dict[str, type[StorageManager]] = {}\n\n    @classmethod\n    def register(cls, manager_type: str):\n        """Register a StorageManager class."""\n\n        def decorator(manager_cls: type[StorageManager]):\n            if not issubclass(manager_cls, StorageManager):\n                raise TypeError(\n                    f"manager_cls {getattr(manager_cls, \'__name__\', repr(manager_cls))} must be "\n                    f"a subclass of StorageManager"\n                )\n            cls._registry[manager_type] = manager_cls\n            return manager_cls\n\n        return decorator\n\n    @classmethod\n    def create(cls, manager_type: str, controller_info: ZMQServerInfo, config: dict[str, Any]) -> StorageManager:\n        """Create and return a StorageManager instance."""\n        assert manager_type in cls._registry, (\n            f"Unknown manager_type: {manager_type}. Supported managers include: {list(cls._registry.keys())}"\n        )\n        return cls._registry[manager_type](controller_info, config)\n\n\nclass KVStorageManager(StorageManager):\n    """\n    A storage manager that uses a key-value (KV) backend (e.g., YuanRong) to store and retrieve tensor data.\n    It maps structured metadata (BatchMeta) to flat lists of keys and values for efficient KV operations.\n    """\n\n    def __init__(self, controller_info: ZMQServerInfo, config: dict[str, Any]):\n        """\n        Initialize the KVStorageManager with configuration.\n        """\n        client_name = config.get("client_name", None)\n        if client_name is None:\n            raise ValueError("Missing client_name in config")\n        super().__init__(controller_info, config)\n        self.storage_client = StorageClientFactory.create(client_name, config)\n        self._multi_threads_executor: ThreadPoolExecutor | None = None\n        self._executor_finalizer = weakref.finalize(self, self._shutdown_executor, self._multi_threads_executor)\n\n    @staticmethod\n    def _generate_keys(field_names: list[str], global_indexes: list[int]) -> list[str]:\n        """\n        Generate KV keys in the format \'global_index@field_name\' for all sample-field pairs.\n        Keys are generated in sorted order by field name first, then by global index,\n        ensuring consistent ordering for batched operations.\n\n        Args:\n            field_names : list of field names.\n            global_indexes : list of global indexes.\n        Returns:\n            list[str]: List of keys, e.g., [\'0@field_a\', \'1@field_a\', \'0@field_b\', ...]\n        """\n        sorted_fields = sorted(field_names)\n        keys_suffixes = ["@" + f for f in sorted_fields]\n        keys_prefixes = [f"{i}" for i in global_indexes]\n        return [pfx + sfx for sfx, pfx in itertools.product(keys_suffixes, keys_prefixes)]\n\n    @staticmethod\n    def _generate_values(data: TensorDict) -> list[Any]:\n        """\n        Extract and flatten values from a TensorDict in field-major order.\n        Values are ordered by sorted field names, then by row (sample) order within each field.\n        This matches the key order generated by `_generate_keys`.\n\n        Args:\n            data (TensorDict): Input data where keys are field names and values are tensors or any type\n                               wrapped by NonTensorStack.\n        Returns:\n            list[Any]: Flattened list of values, e.g.,\n                       [data[field_a][0], data[field_a][1], data[field_a][2], ..., data[field_b][0], ...]\n        """\n        results: list[Any] = []\n        for field in sorted(data.keys()):\n            field_data = data[field]\n            if isinstance(field_data, Tensor) and field_data.is_nested:\n                results.extend(field_data.unbind())\n            else:\n                results.extend(field_data)\n        return results\n\n    @staticmethod\n    def _shutdown_executor(thread_executor: ThreadPoolExecutor | None) -> None:\n        """\n        A static method to ensure no strong reference to \'self\' is held within the\n        finalizer\'s callback, enabling proper garbage collection.\n        """\n        if thread_executor:\n            thread_executor.shutdown(wait=False)\n\n    def _get_executor(self) -> ThreadPoolExecutor:\n        """Lazy Creating multi-thread executor for speeding up \'_merge_tensors_to_tensordict\'"""\n        if self._multi_threads_executor is None:\n            ray_context = ray.get_runtime_context()\n            is_in_ray_actor_or_task = ray_context.get_actor_id() is not None or ray_context.get_task_id() is not None\n\n            if is_in_ray_actor_or_task:\n                # In ray actor:\n                ray_assigned_cpus = ray_context.get_assigned_resources().get("CPU", 1)\n                # num_threads must be 2 at least.\n                num_threads = max(2, int(ray_assigned_cpus))\n                num_threads = min(num_threads, LIMIT_THREADS_PER_MANAGER_IN_RAY_ACTOR)\n            else:\n                # In Driver:\n                # num_threads must be 2 at least.\n                num_threads = max(2, os.cpu_count() or 2)\n                num_threads = min(num_threads, LIMIT_THREADS_PER_MANAGER_IN_DRIVER)\n\n            self._num_threads = num_threads\n            self._multi_threads_executor = ThreadPoolExecutor(\n                max_workers=self._num_threads, thread_name_prefix="KVStorageManager"\n            )\n\n        assert self._multi_threads_executor is not None\n        return self._multi_threads_executor\n\n    def _merge_tensors_to_tensordict(self, metadata: BatchMeta, values: list[Any]) -> TensorDict:\n        """\n        Reconstruct a TensorDict from a list of values using metadata.\n        The values list is assumed to be in the same order as keys generated by `_generate_keys`.\n        According to field names and global indexes in metadata, this method can determine\n        which dict key and which row this value belongs to. Then it reshapes the flat values list\n        back into a structured TensorDict .\n\n        Args:\n            metadata (BatchMeta): Metadata containing global indexes and field names.\n            values (list[Any]): List of values in field-major order.\n        Returns:\n            TensorDict: Reconstructed tensor dictionary with batch size equal to number of samples.\n        """\n        num_samples = len(metadata.global_indexes)\n        field_names = sorted(metadata.field_names)\n        num_fields = len(field_names)\n        expected_length = num_samples * num_fields\n        if len(values) != expected_length:\n            raise ValueError(f"Length of values ({len(values)}) does not match expected ({expected_length})")\n\n        if not values:\n            return TensorDict({}, batch_size=num_samples)\n\n        def process_field(field_idx: int):\n            """\n            for each field:\n            1. compute chunk (Each chunk is a slice of the values list\n                and All data in the chunk belong to the same field of tensordict.)\n            2. if first or last value of chunk is not tensor, use NonTensorStack\n            3. try as_nested_tensor (jagged layout)\n            4. if failed, try as_nested_tensor (strided layout)\n            5. if failed, finally use NonTensorStack\n\n            note: we use first value and last value to Estimate the situation of the entire chunk.\n            """\n            field = field_names[field_idx]\n            chunk = values[field_idx * num_samples : (field_idx + 1) * num_samples]\n            if not chunk:\n                return field, None\n            first_value, last_value = chunk[0], chunk[-1]\n\n            if not (isinstance(first_value, torch.Tensor) and isinstance(last_value, torch.Tensor)):\n                return field, NonTensorStack(*chunk)\n\n            # Scalar tensors cannot be represented as jagged nested tensors;\n            # stack them densely to avoid noisy fallback warnings.\n            if all(isinstance(v, torch.Tensor) for v in chunk) and all(v.dim() == 0 for v in chunk):\n                return field, torch.stack(chunk)\n\n            try:\n                return field, torch.nested.as_nested_tensor(chunk, layout=torch.jagged)\n            except (RuntimeError, TypeError):\n                try:\n                    return field, torch.nested.as_nested_tensor(chunk, layout=torch.strided)\n                except (RuntimeError, TypeError):\n                    return field, NonTensorStack(*chunk)\n\n        executor = self._get_executor()\n        use_multi_threads = num_fields > 1 and executor is not None\n        if use_multi_threads:\n            # Prioritize processing fields with larger tensor sizes to improve parallel efficiency\n            field_sizes = []\n            for i in range(num_fields):\n                _first_value = values[i * num_samples]\n                if isinstance(_first_value, torch.Tensor):\n                    size = _first_value.nelement() * _first_value.element_size()\n                else:\n                    size = 0\n                field_sizes.append(size)\n            indexed_tasks = sorted(range(num_fields), key=lambda i: field_sizes[i], reverse=True)\n            results = list(executor.map(process_field, indexed_tasks))\n        else:\n            results = [process_field(i) for i in range(num_fields)]\n\n        merged_data = {field: data for field, data in results if data is not None}\n        return TensorDict(merged_data, batch_size=num_samples)\n\n    @staticmethod\n    def _get_shape_type_custom_backend_meta_list(\n        metadata: BatchMeta,\n    ) -> tuple[list[torch.Size], list[torch.dtype], list[Any]]:\n        """\n        Extract the expected shape, dtype, and custom_backend_meta for each field-sample pair in metadata.\n        The order matches the key/value order: sorted by field name, then by global index.\n\n        Args:\n            metadata (BatchMeta): Metadata containing sample and field information.\n        Returns:\n            tuple[list[torch.Size], list[torch.dtype], list[Any]]: the shape list, dtype list and\n            custom meta list for each tensor to be retrieved.\n        """\n        shapes = []\n        dtypes = []\n        custom_backend_meta_list = []\n\n        for field_name in sorted(metadata.field_names):\n            field_shape = metadata.get_shapes(field_name)\n            field_dtype = metadata.get_dtypes(field_name)\n\n            shapes.extend(field_shape)\n            dtypes.extend(field_dtype)\n\n            custom_backend_meta_list.extend(\n                [metadata._custom_backend_meta[i].get(field_name, None) for i in range(metadata.size)]\n            )\n        return shapes, dtypes, custom_backend_meta_list\n\n    async def put_data(\n        self, data: TensorDict, metadata: BatchMeta, data_parser: Callable[[Any], Any] | None = None\n    ) -> None:\n        """\n        Store tensor data in the backend storage and notify the controller.\n        """\n        if data_parser is not None:\n            raise NotImplementedError(\n                "data_parser is not supported for KV-based backends (MooncakeStore, Yuanrong, RayStore)."\n            )\n\n        num_samples = len(metadata.global_indexes)\n        if data.batch_size[0] != num_samples:\n            raise ValueError(f"Batch size of data ({data.batch_size[0]}) does not match expected ({num_samples})")\n\n        if data.batch_size[0] == 0:\n            logger.warning("Attempted to put data with batch size 0. Operation will be skipped.")\n            return\n\n        # Generate keys and values.\n        # metadata.field_names is legacy; generate keys/values from the actual data field names instead.\n        data_field_names = list(sorted(data.keys()))\n        keys = self._generate_keys(data_field_names, metadata.global_indexes)\n        values = self._generate_values(data)\n\n        loop = asyncio.get_event_loop()\n        custom_backend_meta = await loop.run_in_executor(None, self.storage_client.put, keys, values)\n\n        field_schema = extract_field_schema(data)\n\n        per_field_custom_backend_meta: dict[int, dict[str, Any]] = {}\n        if custom_backend_meta:\n            if len(custom_backend_meta) != len(keys):\n                raise ValueError(\n                    f"Length of custom_backend_meta ({len(custom_backend_meta)}) does not match expected ({len(keys)})"\n                )\n            global_index_to_position = {global_index: i for i, global_index in enumerate(metadata.global_indexes)}\n\n            for global_idx in metadata.global_indexes:\n                per_field_custom_backend_meta[global_idx] = {}\n\n            for (field_name, global_idx), meta_value in zip(\n                itertools.product(data_field_names, metadata.global_indexes),\n                custom_backend_meta,\n                strict=True,\n            ):\n                per_field_custom_backend_meta[global_idx][field_name] = meta_value\n                # TODO: There should not visit private property of metadata,\n                #       we should consider to add a public method in BatchMeta to set custom_backend_meta in the future.\n                metadata._custom_backend_meta[global_index_to_position[global_idx]][field_name] = meta_value\n\n        # Get current data partition id\n        partition_id = metadata.partition_ids[0]\n\n        await self.notify_data_update(\n            partition_id,\n            metadata.global_indexes,\n            field_schema,\n            per_field_custom_backend_meta,\n        )\n\n    async def get_data(self, metadata: BatchMeta) -> TensorDict:\n        """\n        Retrieve tensor data from the backend storage.\n\n        Fetches tensors using the provided metadata, reconstructs them with the\n        correct shapes and dtypes, and merge them as a TensorDict according to metadata.\n        """\n        if not metadata.field_names:\n            logger.warning("Attempted to get data, but metadata contains no fields.")\n            return TensorDict({}, batch_size=len(metadata))\n        keys = self._generate_keys(metadata.field_names, metadata.global_indexes)\n        shapes, dtypes, custom_backend_meta = self._get_shape_type_custom_backend_meta_list(metadata)\n        values = self.storage_client.get(\n            keys=keys, shapes=shapes, dtypes=dtypes, custom_backend_meta=custom_backend_meta\n        )\n        return self._merge_tensors_to_tensordict(metadata, values)\n\n    async def clear_data(self, metadata: BatchMeta) -> None:\n        """Remove stored data associated with the given metadata."""\n\n        if not metadata.field_names:\n            raise RuntimeError(\n                "Fail to clear_data for key-value based backends due to lack of `field_names` in BatchMeta"\n            )\n\n        keys = self._generate_keys(metadata.field_names, metadata.global_indexes)\n        _, _, custom_meta = self._get_shape_type_custom_backend_meta_list(metadata)\n        self.storage_client.clear(keys=keys, custom_backend_meta=custom_meta)\n'
_MODULE_SOURCE_SHA = 'fa01dc8c85587769882a423ec82e598989047e7dcbe5d56d2c96381d3f35813f'
_SOURCE_SHA = '3fa69c8063c07a2fd267a2e8d70ecf2b405f2ec6f931a2cc0f93b888f6fff023'
_KEYS = ('jittor_verl', 'jittor_verl._common', 'jittor_verl.transfer_queue_schema',
         'jittor', 'jittor.compat', 'jittor.compat.module_patcher', 'transfer_queue',
         'transfer_queue.storage', 'transfer_queue.storage.managers',
         'transfer_queue.storage.managers.base')


class OpaqueShape:
    """HOST shape carrier deliberately has no generic pickle protocol."""
    def __init__(self, dimensions):
        self.dimensions = dimensions
    def __iter__(self):
        return iter(self.dimensions)
    def __reduce__(self):
        raise TypeError('shape carrier must not escape metadata boundary')


class TestTransferQueueSchema(unittest.TestCase):
    def setUp(self):
        self.saved = {key: sys.modules[key] for key in _KEYS if key in sys.modules}
        self.tmp = tempfile.TemporaryDirectory(prefix='verl-TQ-schema-')
        self.root = Path(self.tmp.name)
        self.callbacks, self.patches, self.transactions = {}, [], []
        for key in ('jittor_verl', 'jittor', 'jittor.compat', 'transfer_queue',
                    'transfer_queue.storage', 'transfer_queue.storage.managers'):
            module = types.ModuleType(key)
            module.__path__ = []
            sys.modules[key] = module
        sys.modules['transfer_queue'].__version__ = '0.1.9'
        common = types.ModuleType('jittor_verl._common')
        class UnsupportedAdapterVersion(ImportError):
            pass
        self.Unsupported = UnsupportedAdapterVersion
        common.UnsupportedAdapterVersion = UnsupportedAdapterVersion
        def required_patch(callback):
            callback._jittor_required_patch = True
            return callback
        def require_version(package, supported, source_version=None):
            actual = getattr(sys.modules.get(package), '__version__', source_version)
            if actual not in supported:
                raise UnsupportedAdapterVersion('unsupported loaded version')
            return actual
        common.required_patch, common.require_version = required_patch, require_version
        sys.modules[common.__name__] = common
        public = types.ModuleType('jittor.compat.module_patcher')
        def register_module_patch(path, callback):
            row = self.callbacks.setdefault(path, [])
            if not any(value is callback for value in row):
                row.append(callback)
            return callback
        def patch_method(owner, name, replacement, expected):
            if getattr(owner, name) is not expected:
                raise RuntimeError('expected-owner conflict')
            row = (owner, name, expected, replacement)
            self.patches.append(row)
            if self.transactions:
                self.transactions[-1].append(row)
            setattr(owner, name, replacement)
            return row
        public.register_module_patch, public.patch_method = register_module_patch, patch_method
        self.public = public
        sys.modules[public.__name__] = public
        self.messages, self.warnings = [], []
        outer = self
        class Message:
            @classmethod
            def create(cls, **kwargs):
                outer.messages.append(kwargs)
                return types.SimpleNamespace(serialize=lambda: pickle.dumps(kwargs))
        self.source_file = self.root / 'base.py'
        self.source_file.write_text(_ORIGINAL_BASE)
        # Compile the fixed complete source, but never execute its imports or
        # unrelated class bodies. Only the real notify code is bound to HOST
        # globals and an explicit stand-in manager for this ownership contract.
        spec = importlib.util.spec_from_file_location(
            'transfer_queue.storage.managers.base', self.source_file)
        self.module = importlib.util.module_from_spec(spec)
        vars(self.module).update(
            asyncio=asyncio, Any=Any, ZMQMessage=Message,
            ZMQRequestType=types.SimpleNamespace(NOTIFY_DATA_UPDATE='notify'),
            logger=types.SimpleNamespace(warning=lambda message: self.warnings.append(message)))
        sys.modules[self.module.__name__] = self.module
        compiled = compile(_ORIGINAL_BASE, str(self.source_file), 'exec',
                           dont_inherit=True, optimize=sys.flags.optimize)
        class_code = next(code for code in compiled.co_consts
                          if isinstance(code, types.CodeType) and code.co_name == 'StorageManager')
        method_code = next(code for code in class_code.co_consts
                           if isinstance(code, types.CodeType) and code.co_name == 'notify_data_update')
        method = types.FunctionType(method_code, vars(self.module),
                                    'notify_data_update', argdefs=(None,))
        self.module.StorageManager = type(
            'StorageManager', (), {'__module__': self.module.__name__,
                                   'notify_data_update': method})
        self.owner = self.module.StorageManager
        self.original = self.owner.notify_data_update
        here = Path(__file__).resolve().parent.parent
        product = next(path for path in [here/'jittor_verl/transfer_queue_schema.py',
                       here/'product/jittor_verl/transfer_queue_schema.py'] if path.is_file())
        self.product = self.load_module('jittor_verl.transfer_queue_schema', product)
        self.version_patch = mock.patch('importlib.metadata.version', return_value='0.1.9')
        self.version_patch.start()

    def load_module(self, name, path, globals_extra=None):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        if globals_extra:
            vars(module).update(globals_extra)
        sys.modules[name] = module
        exec(compile(path.read_text(), str(path), 'exec'), vars(module))
        return module

    def tearDown(self):
        self.version_patch.stop()
        for key in _KEYS:
            sys.modules.pop(key, None)
        sys.modules.update(self.saved)
        self.tmp.cleanup()

    @contextmanager
    def public_transaction(self):
        records = []
        self.transactions.append(records)
        try:
            yield
        except BaseException:
            for owner, name, previous, replacement in reversed(records):
                if getattr(owner, name) is replacement:
                    setattr(owner, name, previous)
            raise
        finally:
            self.transactions.pop()

    async def call_original_path(self, schema, error=None, indexes=None, custom=None):
        manager = self.owner()
        manager.controller_info = object()
        manager.storage_manager_id = 'HOST-contract'
        manager._notify_loop = asyncio.get_running_loop()
        received = []
        async def notify(payload):
            received.append(payload)
            if error is not None:
                raise error
        manager._notify_and_wait = notify
        indexes = [2, 9] if indexes is None else indexes
        result = await manager.notify_data_update('train', indexes, schema, custom)
        return result, received, indexes

    def test_fixed_original_source_and_required_registration(self):
        self.assertEqual(hashlib.sha256(_ORIGINAL_NOTIFY.encode()).hexdigest(), _SOURCE_SHA)
        self.assertEqual(hashlib.sha256(_ORIGINAL_BASE.encode()).hexdigest(), _MODULE_SOURCE_SHA)
        self.product.register()
        self.product.register()
        self.assertEqual(self.callbacks, {'transfer_queue.storage.managers.base': [self.product.patch_storage_manager]})
        self.assertTrue(self.product.patch_storage_manager._jittor_required_patch)

    def test_explicit_registrar_does_not_import_framework(self):
        sys.modules.pop('jittor.compat.module_patcher')
        entries = []
        self.product.register(lambda *entry: entries.append(entry))
        self.assertEqual(entries, [(self.product._MODULE, self.product.patch_storage_manager)])
        self.assertNotIn('jittor.compat.module_patcher', sys.modules)

    def test_same_shape_values_and_no_input_mutation(self):
        dtype, nested = object(), [(2, 3), (4, 3)]
        opaque = OpaqueShape([2, 3])
        schema = {'x': {'dtype': dtype, 'shape': opaque, 'is_nested': False,
                        'is_non_tensor': False, 'per_sample_shapes': nested}}
        normalized = self.product._schema_for_notification(schema)
        self.assertIsNot(normalized, schema)
        self.assertIsNot(normalized['x'], schema['x'])
        self.assertEqual(normalized['x']['shape'], (2, 3))
        self.assertIs(normalized['x']['dtype'], dtype)
        self.assertIs(normalized['x']['per_sample_shapes'], nested)
        self.assertIs(schema['x']['shape'], opaque)
        self.assertIs(schema['x']['per_sample_shapes'], nested)

    def test_none_empty_and_nested_tensor_shape_metadata(self):
        nested = {2: (1, 4), 9: (3, 4)}
        schema = {'none': {'shape': None}, 'scalar': {'shape': OpaqueShape([])},
                  'nested': {'shape': OpaqueShape([1, 4]), 'per_sample_shapes': nested},
                  'no_shape_key': {'dtype': None}}
        actual = self.product._schema_for_notification(schema)
        self.assertIsNone(actual['none']['shape'])
        self.assertEqual(actual['scalar']['shape'], ())
        self.assertEqual(actual['nested']['shape'], (1, 4))
        self.assertIs(actual['nested']['per_sample_shapes'], nested)
        self.assertNotIn('shape', actual['no_shape_key'])

    def test_empty_schema(self):
        schema = {}
        self.assertEqual(self.product._schema_for_notification(schema), {})
        self.assertIsNot(self.product._schema_for_notification(schema), schema)

    def test_real_original_async_delegate_once_with_ordinary_metadata(self):
        self.product.patch_storage_manager(self.module)
        dtype, custom, indexes = 'float16', {2: {'other': 'tag'}}, [2, 9]
        shapes = [(2, 3), (4, 3)]
        schema = {'x': {'shape': OpaqueShape([2, 3]), 'dtype': dtype,
                        'is_nested': True, 'is_non_tensor': False, 'per_sample_shapes': shapes}}
        result, received, actual_indexes = asyncio.run(self.call_original_path(schema, indexes=indexes, custom=custom))
        self.assertIsNone(result)
        self.assertEqual(len(received), 1)
        self.assertEqual(len(self.messages), 1)
        body = self.messages[0]['body']
        self.assertIs(body['global_indexes'], indexes)
        self.assertIs(actual_indexes, indexes)
        self.assertIs(body['custom_backend_meta'], custom)
        self.assertEqual(body['field_schema']['x']['shape'], (2, 3))
        self.assertEqual(body['field_schema']['x']['per_sample_shapes'], {2: (2, 3), 9: (4, 3)})
        self.assertEqual(pickle.loads(received[0])['body']['field_schema']['x']['shape'], (2, 3))
        self.assertIs(schema['x']['per_sample_shapes'], shapes)
        self.assertIsInstance(schema['x']['shape'], OpaqueShape)

    def test_no_controller_preserves_original_unused_schema_early_return(self):
        self.product.patch_storage_manager(self.module)
        manager = self.owner()
        manager.controller_info = None
        manager.storage_manager_id = 'HOST-early-return'
        async def call():
            return await manager.notify_data_update('train', object(), object(), object())
        self.assertIsNone(asyncio.run(call()))
        self.assertEqual(len(self.warnings), 1)
        self.assertEqual(self.messages, [])

    def test_delegate_exception_propagates_same_instance(self):
        self.product.patch_storage_manager(self.module)
        failure = RuntimeError('original notification failed')
        with self.assertRaises(RuntimeError) as result:
            asyncio.run(self.call_original_path({'x': {'shape': (2,)}}, error=failure))
        self.assertIs(result.exception, failure)
        self.assertEqual(len(self.messages), 1)

    def test_original_per_sample_length_error_is_preserved(self):
        self.product.patch_storage_manager(self.module)
        with self.assertRaisesRegex(ValueError, 'per_sample_shapes length'):
            asyncio.run(self.call_original_path({'x': {'shape': (2,), 'per_sample_shapes': [(2,)]}}))
        self.assertEqual(self.messages, [])

    def test_noninteger_dimension_is_not_invented(self):
        with self.assertRaises(TypeError):
            self.product._schema_for_notification({'x': {'shape': [2.5]}})

    def test_wrong_schema_types_rejected(self):
        for value in [None, [], {'x': []}]:
            with self.subTest(value=value), self.assertRaises(self.Unsupported):
                self.product._schema_for_notification(value)

    def test_idempotence_and_exact_original_delegate(self):
        self.assertTrue(self.product.patch_storage_manager(self.module))
        wrapped = self.owner.notify_data_update
        self.assertIs(wrapped.__wrapped__, self.original)
        self.assertFalse(self.product.patch_storage_manager(self.module))
        self.assertIs(self.owner.notify_data_update, wrapped)
        self.assertEqual(len(self.patches), 1)

    def test_unknown_existing_owner_rejected_without_overwrite(self):
        async def foreign(*args, **kwargs):
            return None
        self.owner.notify_data_update = foreign
        with self.assertRaises(self.Unsupported):
            self.product.patch_storage_manager(self.module)
        self.assertIs(self.owner.notify_data_update, foreign)
        self.assertEqual(self.patches, [])

    def test_external_owner_after_install_rejected(self):
        self.product.patch_storage_manager(self.module)
        async def foreign(*args, **kwargs):
            return None
        self.owner.notify_data_update = foreign
        with self.assertRaises(self.Unsupported):
            self.product.patch_storage_manager(self.module)
        self.assertIs(self.owner.notify_data_update, foreign)
        self.assertEqual(len(self.patches), 1)

    def test_unsupported_installed_version_rejected(self):
        with mock.patch('importlib.metadata.version', return_value='0.1.8'):
            with self.assertRaises(self.Unsupported):
                self.product.patch_storage_manager(self.module)
        self.assertIs(self.owner.notify_data_update, self.original)

    def test_unsupported_loaded_version_rejected(self):
        sys.modules['transfer_queue'].__version__ = '0.1.8'
        with self.assertRaises(self.Unsupported):
            self.product.patch_storage_manager(self.module)
        self.assertEqual(self.patches, [])

    def test_source_change_rejected(self):
        self.source_file.write_text(self.source_file.read_text().replace('normalized_field_schema = {}', 'normalized_field_schema = dict()'))
        with self.assertRaises(self.Unsupported):
            self.product.patch_storage_manager(self.module)
        self.assertEqual(self.patches, [])

    def test_runtime_code_change_rejected(self):
        code = self.original.__code__
        self.original.__code__ = code.replace(co_consts=code.co_consts + ('changed runtime',))
        with self.assertRaises(self.Unsupported):
            self.product.patch_storage_manager(self.module)
        self.assertEqual(self.patches, [])

    def test_runtime_default_change_rejected(self):
        self.original.__defaults__ = (object(),)
        with self.assertRaises(self.Unsupported):
            self.product.patch_storage_manager(self.module)
        self.assertEqual(self.patches, [])

    def test_public_transaction_rollback_and_reapply(self):
        with self.assertRaisesRegex(RuntimeError, 'later hook'):
            with self.public_transaction():
                self.product.patch_storage_manager(self.module)
                raise RuntimeError('later hook')
        self.assertIs(self.owner.notify_data_update, self.original)
        self.assertTrue(self.product.patch_storage_manager(self.module))
        self.assertEqual(len(self.patches), 2)

    def test_rollback_preserves_external_replacement(self):
        async def foreign(*args, **kwargs):
            return None
        with self.assertRaisesRegex(RuntimeError, 'later hook'):
            with self.public_transaction():
                self.product.patch_storage_manager(self.module)
                self.owner.notify_data_update = foreign
                raise RuntimeError('later hook')
        self.assertIs(self.owner.notify_data_update, foreign)

    def test_owned_wrapper_runtime_code_change_rejected(self):
        self.product.patch_storage_manager(self.module)
        wrapped = self.owner.notify_data_update
        controls = [
            ('__code__', wrapped.__code__.replace(co_consts=wrapped.__code__.co_consts + ('changed',))),
            ('__defaults__', (object(),)),
            ('__kwdefaults__', {'changed': True}),
        ]
        for attribute, replacement in controls:
            previous = getattr(wrapped, attribute)
            with self.subTest(attribute=attribute):
                try:
                    setattr(wrapped, attribute, replacement)
                    with self.assertRaises(self.Unsupported):
                        self.product.patch_storage_manager(self.module)
                finally:
                    setattr(wrapped, attribute, previous)
        self.assertEqual(len(self.patches), 1)


if __name__ == '__main__':
    unittest.main()
