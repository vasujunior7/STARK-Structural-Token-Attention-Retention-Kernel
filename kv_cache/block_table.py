from typing import List, Optional
from .block import PhysicalBlock, LogicalBlock

class BlockTable:
    """
    Per-sequence mapping from logical blocks to physical blocks.
    Each sequence maintains its own block table.
    """
    def __init__(self, block_size: int):
        self.block_size = block_size
        self.logical_blocks: List[LogicalBlock] = []
    
    def num_blocks(self) -> int:
        return len(self.logical_blocks)
    
    def num_tokens(self) -> int:
        return len(self.logical_blocks) * self.block_size
    
    def get_physical_block_ids(self) -> List[int]:
        return [
            lb.physical_block.block_id 
            for lb in self.logical_blocks 
            if lb.is_mapped
        ]
    
    def add_block(self, physical_block: PhysicalBlock):
        logical_id = len(self.logical_blocks)
        lb = LogicalBlock(logical_id=logical_id, physical_block=physical_block)
        self.logical_blocks.append(lb)
        physical_block.acquire()

    def free_last_block(self) -> Optional[PhysicalBlock]:
        """Free the most recently added block. Returns freed PhysicalBlock."""
        if not self.logical_blocks:
            return None
        
        last_logical = self.logical_blocks.pop()
        
        physical_block = last_logical.physical_block
        
        # 3. Release it (which decrements the ref_count)
        if physical_block is not None:
            physical_block.release()
            
        return physical_block

