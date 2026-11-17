"""HOST-only actual pinned schema rewrite with non-picklable shape stand-ins.

No real tensor/math/transport qualification; run on the authorized server only.
The reused source/ownership fixture retains upstream notices in its full sources.
"""
import copy
from pathlib import Path
import pickle
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_transfer_queue_tensors as fixtures


class RawShape:
    def __init__(self, *dimensions): self.dimensions = dimensions
    def __iter__(self): return iter(self.dimensions)
    def __len__(self): return len(self.dimensions)
    def __getitem__(self, index): return self.dimensions[index]
    def __reduce_ex__(self, protocol): raise TypeError('HOST nonportable shape')


class DenseShapeFixture(fixtures.Tensor):
    def __getitem__(self, index):
        result = super().__getitem__(index)
        if isinstance(index, int): result.shape = RawShape(*result.shape)
        return result


class TestTensorSchemaShapes(unittest.TestCase):
    def setUp(self):
        self.fx = fixtures.TestTransferQueueTensors('test_source_pins_and_exact_three_owned_targets')
        self.fx.setUp(); self.addCleanup(self.fx.tearDown)

    def test_dense_seed_shape_becomes_plain_pickle_tuple(self):
        value = DenseShapeFixture((2, 1)); data = fixtures.Batch({'seed': value})
        before = self.fx.schema.extract_field_schema(data)
        with self.assertRaises(TypeError): copy.deepcopy(before)
        self.fx.adapter.patch_module(self.fx.schema)
        result = self.fx.schema.extract_field_schema(data)
        self.assertEqual(result['seed'], {'dtype':'float16','shape':(1,), 'is_nested':False,'is_non_tensor':False})
        self.assertIs(type(result['seed']['shape']), tuple)
        self.assertEqual(copy.deepcopy(result), result)
        self.assertEqual(pickle.loads(pickle.dumps(result)), result)
        self.assertIs(data['seed'], value); self.assertEqual(value.shape,(2,1))

    def test_canonical_output_shape_uses_same_lossless_metadata(self):
        value = fixtures.Nested(); data = fixtures.Batch({'log_probs': value})
        project = self.fx.torch.as_tensor
        def public_projection(*args, **kwargs):
            result = project(*args, **kwargs)
            result.shape = RawShape(*result.shape)
            return result
        self.fx.torch.as_tensor = public_projection
        self.fx.adapter.patch_module(self.fx.schema)
        result = self.fx.schema.extract_field_schema(data)
        self.assertEqual(result['log_probs'], {'dtype':'float16','shape':(3,), 'is_nested':True,
                    'is_non_tensor':False,'per_sample_shapes':[(3,),(5,)]})
        self.assertEqual(copy.deepcopy(result), result)
        self.assertEqual(pickle.loads(pickle.dumps(result)), result)
        self.assertIs(data['log_probs'],value)
        self.assertEqual([row.shape for row in value.rows],[(3,),(5,)])

    def test_non_tensor_none_branch_unchanged(self):
        values = [{'tag':'a'}, {'tag':'b'}]; data=fixtures.Batch({'metadata':values})
        original = self.fx.schema.extract_field_schema(data)
        self.fx.adapter.patch_module(self.fx.schema)
        result = self.fx.schema.extract_field_schema(data)
        self.assertEqual(result, original)
        self.assertIsNone(result['metadata']['shape']);self.assertIsNone(result['metadata']['dtype'])
        self.assertTrue(result['metadata']['is_non_tensor']);self.assertIs(data['metadata'],values)

    def test_index_protocol_empty_shape_and_float_rejection(self):
        class Dimension:
            def __index__(self): return 577
        helper=self.fx.adapter._transport_sample_shape
        self.assertEqual(helper(RawShape(Dimension())),(577,))
        self.assertIs(type(helper(RawShape(Dimension()))[0]),int)
        self.assertEqual(helper(RawShape()),())
        shape=RawShape(244.5)
        with self.assertRaises(TypeError): helper(shape)
        self.assertEqual(shape.dimensions,(244.5,))


if __name__ == '__main__': unittest.main()
