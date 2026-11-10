# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The TransferQueue Team
# Copyright 2025 The vLLM project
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
# Exact excerpts from Ascend/TransferQueue 690b01afb59d3e1a28516e66152a4577dbd66102.
# Host fixtures only; no runtime or numerical support claim.

def extract_field_schema(data: TensorDict) -> dict[str, dict[str, Any]]:
    """Extract field-level schema from TensorDict."""
    field_schema: dict[str, dict[str, Any]] = {}
    batch_size = data.batch_size[0]

    if batch_size == 0:
        logger.warning("Trying to extract field schema for empty batch. No action is taken.")
        return field_schema

    for field_name, value in data.items():
        is_tensor = isinstance(value, torch.Tensor)
        is_nested = is_tensor and value.is_nested

        if is_nested:
            unbound = value.unbind()
            if len(unbound) != batch_size:
                raise ValueError(
                    f"Inconsistent batch dimension for field '{field_name}': "
                    f"expected batch_size[0]={batch_size}, got nested tensor composed of {len(unbound)} tensors"
                )
            first_item = unbound[0]
        elif is_tensor:
            if value.shape[0] != batch_size:
                raise ValueError(
                    f"Inconsistent batch dimension for field '{field_name}': "
                    f"expected batch_size[0]={batch_size}, got value.shape[0]={value.shape[0]}"
                )
            if len(value.shape) == 1:
                logger.info(f"Receiving 1D tensor for field '{field_name}'. Unsqueeze the last dimension.")
                value = value.unsqueeze(-1)
            first_item = value[0]
        else:
            if len(value) != batch_size:
                raise ValueError(
                    f"Inconsistent batch dimension for field '{field_name}': "
                    f"expected batch_size[0]={batch_size}, got len(value)={len(value)}"
                )
            first_item = value[0]

        if is_tensor:
            sample_shape = first_item.shape
            dtype = getattr(first_item, "dtype", None)
        else:
            sample_shape = None
            dtype = None

        field_meta = {
            "dtype": dtype,
            "shape": sample_shape,
            "is_nested": is_nested,
            "is_non_tensor": not is_tensor,
        }

        # For nested tensors, record per-sample shapes
        if is_nested:
            field_meta["per_sample_shapes"] = [tuple(t.shape) for t in value.unbind()]

        field_schema[field_name] = field_meta

    return field_schema


class MsgpackEncoder:
    def __init__(self):
        self.encoder = msgpack.Encoder(enc_hook=self.enc_hook)

    def enc_hook(self, obj: Any) -> Any:
        """Custom encoding hook for types msgspec doesn't natively support.

        For zero-copy tensor serialization, we need to handle:
        - torch.Tensor: Extract buffer, store metadata
        - TensorDict: Convert to dict structure for recursive processing
        - numpy.ndarray: Convert to tensor for unified handling

        """
        if isinstance(obj, torch.Tensor):
            return self._encode_tensor(obj)

        # Handle TensorDict explicitly for recursive zero-copy
        if isinstance(obj, TensorDictBase):
            return self._encode_tensordict(obj)

        # Numpy arrays: serialize natively unless the dtype contains Python objects.
        if isinstance(obj, np.ndarray):
            if obj.dtype.kind != "O" and not obj.dtype.hasobject:
                try:
                    return self._encode_numpy(obj)
                except (TypeError, RuntimeError, ValueError):
                    # Fallback to pickle for platforms that don't support the view
                    pass
            # Only true object arrays (or structured dtypes with object fields) reach here
            return msgpack.Ext(CUSTOM_TYPE_PICKLE, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))

        if callable(obj):
            # cloudpickle for arbitrary callables (functions, lambdas, functools.partial,
            # callable class instances, bound methods, etc.)
            return msgpack.Ext(CUSTOM_TYPE_CLOUDPICKLE, cloudpickle.dumps(obj))

        # Fallback to pickle for unknown types
        return msgpack.Ext(CUSTOM_TYPE_PICKLE, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
