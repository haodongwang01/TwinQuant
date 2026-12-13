import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from twinquant.kernels.policy import current_request, kernel_request, prefill_chunks, validate_policy


@pytest.mark.parametrize('length,expected', [(1023,False),(1024,True),(1025,True)])
def test_boundary(length,expected):
    assert prefill_chunks(torch.ones(4,length,dtype=torch.bool),length) == (expected,)


def test_per_sequence_padding_mixed_chunk_and_tail():
    assert prefill_chunks(torch.ones(8,256,dtype=torch.bool),256) == (False,)
    valid=torch.ones(2,2049,dtype=torch.bool)
    assert prefill_chunks(valid,1024) == (True,True,False)
    assert prefill_chunks(valid,512) == (False,)*5
    valid[1,1023:]=False
    assert prefill_chunks(valid,2049) == (False,)
    valid[1,:]=False;valid[1,-1024:]=True
    assert prefill_chunks(valid,2049) == (True,)
    # A wide padded input and a strided mask cannot confer eligibility.
    assert prefill_chunks(valid[:,::2],1025) == (False,)


def test_nested_scopes_exceptions_and_thread_isolation():
    assert not current_request().decode_enabled
    with kernel_request('int8_fast','prefill',long_prefill=True):
        assert current_request().prefill_enabled
        with ThreadPoolExecutor(1) as pool:
            assert not pool.submit(lambda:current_request().prefill_enabled).result()
        with pytest.raises(RuntimeError):
            with kernel_request('int8_fast','decode'):
                assert current_request().decode_enabled
                assert not current_request().prefill_enabled
                raise RuntimeError('restore scope')
        assert current_request().prefill_enabled
    assert current_request().phase is None


def test_async_isolation():
    async def worker(phase):
        with kernel_request('int8_fast',phase,long_prefill=True):
            await asyncio.sleep(0)
            return current_request().phase
    async def run():
        return await asyncio.gather(worker('prefill'),worker('decode'))
    assert asyncio.run(run()) == ['prefill','decode']


@pytest.mark.parametrize('value',['int8_prepack','fast',None,False,[]])
def test_invalid_policy(value):
    with pytest.raises(ValueError):validate_policy(value)
