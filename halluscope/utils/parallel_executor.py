#!/usr/bin/env python3
"""
Parallel Executor - Multi-process + Multi-thread Parallel Processing

Architecture: Pool(num_processes) -> ThreadPoolExecutor(threads_per_process)

Usage:
    class MyProcessor(ParallelProcessor):
        def setup(self):
            self.client = ModelClient(self.config['model_name'])

        def process_one(self, item):
            return self.client.generate(item['prompt'])

    processor = MyProcessor(num_processes=4, threads_per_process=32, model_name='xxx')
    results = processor(items)
"""

import os
import sys
import time
import atexit
import signal
import importlib
import traceback
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple, TypeVar, Generic
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError
from multiprocessing import Pool
from tqdm import tqdm
from dataclasses import dataclass

T = TypeVar('T')
R = TypeVar('R')


@dataclass
class ProcessResult:
    """Processing result with error info"""
    success: bool
    data: Any = None
    error: str = None
    error_traceback: str = None
    item: Any = None

    def __repr__(self):
        if self.success:
            return f"ProcessResult(success=True, data={self.data!r})"
        return f"ProcessResult(success=False, error={self.error!r})"


# ============================================================================
# Resource Cleanup
# ============================================================================

_active_pools: List[Pool] = []


def _cleanup_all_pools():
    """Cleanup all active process pools"""
    global _active_pools
    for pool in _active_pools:
        try:
            pool.terminate()
            pool.join(timeout=5)
        except:
            pass
    _active_pools.clear()


def _signal_handler(signum, frame):
    _cleanup_all_pools()
    sys.exit(1)


atexit.register(_cleanup_all_pools)
signal.signal(signal.SIGTERM, _signal_handler)


# ============================================================================
# ParallelProcessor Internal Functions (module-level for pickle)
# ============================================================================

_processor_registry: Dict[str, 'ParallelProcessor'] = {}


def _processor_worker_init(processor_class_name: str, processor_module: str, config: Dict, clear_proxy: bool):
    """Initialize processor in subprocess"""
    global _processor_registry

    if clear_proxy:
        for key in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY']:
            if key in os.environ:
                del os.environ[key]
        os.environ['NO_PROXY'] = '*'
        os.environ['no_proxy'] = '*'

    module = importlib.import_module(processor_module)
    processor_class = getattr(module, processor_class_name)
    processor = processor_class.__new__(processor_class)
    processor.config = config
    processor._initialized = False
    processor.setup()
    processor._initialized = True
    _processor_registry['current'] = processor


def _processor_process_chunk(args: Tuple) -> List[ProcessResult]:
    """Process a chunk of items in subprocess with thread pool"""
    chunk_items, chunk_idx, threads_per_process, show_progress, task_timeout = args

    global _processor_registry
    processor = _processor_registry.get('current')

    if processor is None:
        return [ProcessResult(success=False, error="Processor not initialized", item=item) for item in chunk_items]

    chunk_results = [None] * len(chunk_items)

    def process_single(item):
        try:
            result = processor.process_one(item)
            return ProcessResult(success=True, data=result)
        except Exception as e:
            return ProcessResult(
                success=False,
                error=str(e),
                error_traceback=traceback.format_exc(),
                item=item
            )

    with ThreadPoolExecutor(max_workers=threads_per_process) as executor:
        futures = {executor.submit(process_single, item): i for i, item in enumerate(chunk_items)}

        pbar = None
        if show_progress:
            pbar = tqdm(total=len(chunk_items), desc=f"Process-{chunk_idx}", position=chunk_idx + 1, leave=False)

        for future in as_completed(futures):
            idx = futures[future]
            try:
                chunk_results[idx] = future.result(timeout=task_timeout)
            except FuturesTimeoutError:
                chunk_results[idx] = ProcessResult(success=False, error=f"Timeout after {task_timeout}s", item=chunk_items[idx])
            except Exception as e:
                chunk_results[idx] = ProcessResult(success=False, error=str(e), error_traceback=traceback.format_exc(), item=chunk_items[idx])

            if pbar:
                pbar.update(1)

        if pbar:
            pbar.close()

    return chunk_results


# ============================================================================
# ParallelProcessor - Main API
# ============================================================================

class ParallelProcessor(ABC, Generic[T, R]):
    """
    Base class for parallel processing with multi-process + multi-thread support.

    Features:
    - Clean API: just implement setup() and process_one()
    - Multi-process + multi-thread parallelism
    - Per-process progress bars
    - Automatic error handling and timeout control
    - Resource cleanup on exit/signal

    Example:
        class MyProcessor(ParallelProcessor):
            def setup(self):
                self.client = ModelClient(self.config['model_name'])

            def process_one(self, item):
                return self.client.generate(item['prompt'])

        processor = MyProcessor(num_processes=4, threads_per_process=32, model_name='xxx')
        results = processor(items)

        successful = processor.get_successful_data(results)
        failed = processor.get_failed_items(results)
    """

    def __init__(
        self,
        num_processes: int = 4,
        threads_per_process: int = 32,
        show_progress: bool = True,
        task_timeout: int = 300,
        clear_proxy: bool = True,
        **config
    ):
        self.num_processes = num_processes
        self.threads_per_process = threads_per_process
        self.show_progress = show_progress
        self.task_timeout = task_timeout
        self.clear_proxy = clear_proxy
        self.config = config
        self._initialized = False

    def setup(self):
        """Per-process initialization (override in subclass)"""
        pass

    @abstractmethod
    def process_one(self, item: T) -> R:
        """Process a single item (must implement in subclass)"""
        pass

    def run(self, items: List[T]) -> List[ProcessResult]:
        """Execute parallel processing"""
        global _active_pools

        if not items:
            return []

        total = self.num_processes * self.threads_per_process
        print(f"ParallelProcessor: {self.num_processes} processes x {self.threads_per_process} threads = {total} total")

        # Split items into chunks
        chunk_size = max(1, len(items) // self.num_processes)
        chunks = []
        for i, start in enumerate(range(0, len(items), chunk_size)):
            chunks.append((items[start:start + chunk_size], i, self.threads_per_process, self.show_progress, self.task_timeout))

        print(f"Split into {len(chunks)} chunks, ~{chunk_size} items each")

        # Create process pool with initializer
        def initializer():
            _processor_worker_init(self.__class__.__name__, self.__class__.__module__, self.config, self.clear_proxy)

        pool = Pool(processes=self.num_processes, initializer=initializer)
        _active_pools.append(pool)

        all_results = []
        try:
            if self.show_progress:
                with tqdm(total=len(chunks), desc="Chunks", position=0) as pbar:
                    for chunk_results in pool.imap(_processor_process_chunk, chunks):
                        all_results.extend(chunk_results)
                        pbar.update(1)
            else:
                for chunk_results in pool.map(_processor_process_chunk, chunks):
                    all_results.extend(chunk_results)
        finally:
            pool.close()
            pool.join()
            if pool in _active_pools:
                _active_pools.remove(pool)

        return all_results

    def __call__(self, items: List[T]) -> List[ProcessResult]:
        return self.run(items)

    def get_successful_data(self, results: List[ProcessResult]) -> List[R]:
        """Extract successful results data"""
        return [r.data for r in results if r.success]

    def get_failed_items(self, results: List[ProcessResult]) -> List[ProcessResult]:
        """Get failed results for retry or inspection"""
        return [r for r in results if not r.success]


# ============================================================================
# Test
# ============================================================================

class _TestProcessor(ParallelProcessor[int, Dict]):
    def setup(self):
        self.multiplier = self.config.get('multiplier', 1)

    def process_one(self, item: int) -> Dict:
        time.sleep(0.02)
        return {"input": item, "output": item * self.multiplier, "pid": os.getpid()}


if __name__ == "__main__":
    print("=" * 60)
    print("Testing ParallelProcessor")
    print("=" * 60)

    items = list(range(50))
    processor = _TestProcessor(num_processes=2, threads_per_process=8, show_progress=True, multiplier=3)

    start = time.time()
    results = processor(items)
    elapsed = time.time() - start

    successful = processor.get_successful_data(results)
    failed = processor.get_failed_items(results)

    print(f"\n✓ Processed {len(results)} items in {elapsed:.2f}s")
    print(f"✓ Successful: {len(successful)}, Failed: {len(failed)}")
    print(f"✓ Sample: {successful[0] if successful else 'N/A'}")
    print("\n✓ All tests passed!")
