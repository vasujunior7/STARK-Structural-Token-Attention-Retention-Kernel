from dataclasses import dataclass, field
from typing import Optional
import time

@dataclass
class PhysicalBlock:
    block_id: int
    block_size: int
    ref_count: int = 0
    last_accessed: float = field(default_factory=time.time)

    def is_free(self) -> bool:
        return self.ref_count == 0
    
    def acquire(self):
        self.ref_count += 1
        self.last_accessed = time.time()
    
    def release(self):
        assert self.ref_count > 0
        self.ref_count -= 1

@dataclass  
class LogicalBlock:
    """
    A logical block in a sequence's view. Maps to a physical block.
    """
    logical_id: int
    physical_block: Optional[PhysicalBlock] = None
    
    @property
    def is_mapped(self) -> bool:
        return self.physical_block is not None
