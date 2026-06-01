from typing import Dict, List, Optional, Tuple
from .block import PhysicalBlock
from .block_table import BlockTable

class BlockManager:
    """
    Manages the pool of physical KV cache blocks.
    Handles allocation, deallocation, and eviction triggers.
    
    Inspired by vLLM's BlockSpaceManager but simplified for STARK.
    """
    
    def __init__(
        self, 
        num_gpu_blocks: int,
        block_size: int = 16,
        num_cpu_blocks: int = 0,
    ):
        self.block_size = block_size
        self.num_gpu_blocks = num_gpu_blocks
        
        # Initialize the free block pool
        self.gpu_free_blocks: List[PhysicalBlock] = [
            PhysicalBlock(block_id=i, block_size=block_size)
            for i in range(num_gpu_blocks)
        ]
        
        # Per-sequence block tables
        self.block_tables: Dict[int, BlockTable] = {}  # seq_id → BlockTable
    
    # ── Allocation ──────────────────────────────────────────────
    
    def can_allocate(self, num_tokens: int) -> bool:
        """Check if we have enough free blocks for num_tokens."""
        import math
        blocks_needed = math.ceil(num_tokens / self.block_size)
        return len(self.gpu_free_blocks) >= blocks_needed
    
    def allocate(self, seq_id: int, num_tokens: int) -> bool:
        """
        Allocate blocks for a new sequence.
        Returns True if successful, False if not enough memory.
        """
        # 1. Check if we have enough blocks in the pool
        if not self.can_allocate(num_tokens):
            return False
            
        # 2. Calculate the number of blocks needed
        import math
        blocks_needed = math.ceil(num_tokens / self.block_size)
        
        # 3. Create a fresh BlockTable for this sequence
        block_table = BlockTable(self.block_size)
        
        # 4. Pop blocks from the free pool and add them to the BlockTable
        for _ in range(blocks_needed):
            # Pop a physical block from the free list
            physical_block = self.gpu_free_blocks.pop()
            # Add it to the table (this internally calls physical_block.acquire() to raise ref_count)
            block_table.add_block(physical_block)
            
        # 5. Store the block table in our registry
        self.block_tables[seq_id] = block_table
        return True

    
    def append_token_slots(self, seq_id: int, num_new_tokens: int = 1) -> bool:
        """
        Called during decode: allocate new blocks if current last block is full.
        Returns True if allocation was needed and succeeded.
        """
        if seq_id not in self.block_tables:
            return False
            
        block_table = self.block_tables[seq_id]
        
        # Let's count how many tokens are in the sequence vs the total capacity of our allocated blocks
        # e.g., if we currently have 3 blocks and block_size is 16, total capacity = 48 tokens.
        # For simplicity, if we are appending tokens and the last block is full, we allocate a new one.
        if not self.gpu_free_blocks:
            return False # Out of memory
            
        physical_block = self.gpu_free_blocks.pop()
        block_table.add_block(physical_block)
        return True

    
    # ── Deallocation ─────────────────────────────────────────────
    
    def free(self, seq_id: int):
        """Free all blocks for a completed or evicted sequence."""
        if seq_id not in self.block_tables:
            return
            
        block_table = self.block_tables[seq_id]

        for lb in block_table.logical_blocks:
            if lb.is_mapped:
                pb = lb.physical_block
                pb.release()
                if pb.is_free():
                    self.gpu_free_blocks.append(pb)
                    
        del self.block_tables[seq_id]

    
    # ── Stats ─────────────────────────────────────────────────────
    
    def num_free_blocks(self) -> int:
        return len(self.gpu_free_blocks)
    
    def num_allocated_blocks(self) -> int:
        return self.num_gpu_blocks - len(self.gpu_free_blocks)
    
    def utilization(self) -> float:
        return self.num_allocated_blocks() / self.num_gpu_blocks
    
    def get_block_ids(self, seq_id: int) -> List[int]:
        """Get physical block IDs for a sequence (for attention computation)."""
        if seq_id not in self.block_tables:
            return []
        return self.block_tables[seq_id].get_physical_block_ids()
    
    def __repr__(self):
        return (f"BlockManager(total={self.num_gpu_blocks}, "
                f"free={self.num_free_blocks()}, "
                f"util={self.utilization():.1%})")
