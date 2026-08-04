def calculate_sliding_window_indexes(batch_size, total_slices, num_batches):
    """
    Calculate sliding window reconstruction indexes for overlapping batches.
    Prioritizes coverage first - ensures all slices are covered at least once.
    """
    assert batch_size * num_batches >= total_slices, "Batch size * number of batches must be greater than or equal to total number of slices"

    if num_batches == 1:
        return [(0, min(batch_size - 1, total_slices - 1))]

    max_batches_without_cycling = total_slices - batch_size + 1
    use_cycling = num_batches > max_batches_without_cycling

    if use_cycling:
        print(f"Warning: {num_batches} batches would overflow {total_slices} slices.")
        print(f"Maximum batches without cycling: {max_batches_without_cycling}")
        print(f"Will cycle back and repeat reconstruction when needed.\n")
        step_size = 1
    else:
        min_step_size = (total_slices - batch_size) / (num_batches - 1)
        step_size = int(min_step_size) + (1 if min_step_size != int(min_step_size) else 0)

    overlap = batch_size - step_size
    print(f"Batch size: {batch_size}\nTotal slices: {total_slices}\nNumber of batches: {num_batches}")
    print(f"Step size: {step_size}\nOverlap: {overlap}\n")

    batch_indexes = []
    for i in range(num_batches):
        start_idx = (i * step_size) % (total_slices - batch_size + 1) if use_cycling else i * step_size
        end_idx = min(start_idx + batch_size - 1, total_slices - 1)
        batch_indexes.append((start_idx, end_idx))

    return batch_indexes

def main():

    batch_size = 32
    total_slices = 128
    num_batches = 6

    try:
        indexes = calculate_sliding_window_indexes(batch_size, total_slices, num_batches)

        print("Batch reconstruction indexes:")
        for i, (start, end) in enumerate(indexes):
            print(f"Batch {i+1}: {start}-{end} ({end-start+1} slices)")

        covered_slices = set()
        for start, end in indexes:
            covered_slices.update(range(start, end + 1))

        print(f"\nCoverage verification:")
        print(f"Expected slices: 0-{total_slices-1}")
        print(f"Covered slices: {min(covered_slices)}-{max(covered_slices)}")
        print(f"All slices covered: {len(covered_slices) == total_slices}")

        if len(covered_slices) != total_slices:
            missing = set(range(total_slices)) - covered_slices
            print(f"Missing slices: {sorted(missing)}")

    except ValueError as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
