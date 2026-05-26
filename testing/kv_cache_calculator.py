def compute_kv_cache_size(
    num_layers: int,
    num_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int,
    dtype_bytes: int = 2
) -> dict:
    """
    Compute KV cache memory requirements.
    Return bytes_per_token, total_bytes, total_gb
    """
    bytes_per_token = num_layers * 2 * num_heads * head_dim * dtype_bytes
    total_bytes = bytes_per_token * seq_len * batch_size
    total_gb = total_bytes / (1024**3)
    return {
        "bytes_per_token": bytes_per_token,
        "total_bytes": total_bytes,
        "total_gb": total_gb
    }

if __name__ == "__main__":
    result = compute_kv_cache_size(num_layers=16, num_heads=32, head_dim=64, seq_len=4096, batch_size=1)
    print(f"Bytes per token: {result['bytes_per_token'] / 1024} KB")
    print(f"Total bytes: {result['total_bytes'] / 1024**2} MB")
    print(f"Total GB: {result['total_gb']} GB")
