using Base.Threads

# ==============================================================================
# 1. Data Structures & Representation
# ==============================================================================
struct HardcoreBosonHamiltonian
    t1::Float64
    t2::Float64
    V1::Float64
    V2::Float64
    NN_mask::Vector{UInt128}
    NNN_mask::Vector{UInt128}
end

# ==============================================================================
# 2. Lattice Precomputation (Periodic Boundary Conditions)
# ==============================================================================
function generate_2D_square_lattice_masks(Lx::Int, Ly::Int)
    N_sites = Lx * Ly
    @assert N_sites <= 128 "Number of sites must be <= 128 to fit in UInt128"

    NN_mask = zeros(UInt128, N_sites)
    NNN_mask = zeros(UInt128, N_sites)

    # Helper function to wrap 2D coordinates on a torus and return the 0-based 1D index
    get_idx(x, y) = mod(y, Ly) * Lx + mod(x, Lx)

    for y in 0:(Ly-1)
        for x in 0:(Lx-1)
            i = y * Lx + x

            # Nearest Neighbors (NN) - wrapped
            nn_indices = (
                get_idx(x - 1, y), # Left
                get_idx(x + 1, y), # Right
                get_idx(x, y - 1), # Down
                get_idx(x, y + 1)  # Up
            )
            for idx in nn_indices
                if idx != i # Prevents self-loops on tiny grids (e.g., Lx=1)
                    NN_mask[i+1] |= (UInt128(1) << idx)
                end
            end

            # Next-Nearest Neighbors (NNN) - wrapped
            nnn_indices = (
                get_idx(x - 1, y - 1), # Bottom-Left
                get_idx(x + 1, y - 1), # Bottom-Right
                get_idx(x - 1, y + 1), # Top-Left
                get_idx(x + 1, y + 1)  # Top-Right
            )
            for idx in nnn_indices
                if idx != i
                    NNN_mask[i+1] |= (UInt128(1) << idx)
                end
            end
        end
    end

    return NN_mask, NNN_mask
end

# ==============================================================================
# 3. Zero-Allocation Hamiltonian Application
# ==============================================================================
function apply_H_mutating!(model::HardcoreBosonHamiltonian, state::UInt128, coeff::Float64, target_dict::Dict{UInt128,Float64})
    particles = state
    nn_pairs = 0
    nnn_pairs = 0

    while particles != 0
        i = trailing_zeros(particles)
        particles &= (particles - 1)
        mask_idx = i + 1

        # Step A: Diagonal Energy Setup
        nn_pairs += count_ones(model.NN_mask[mask_idx] & state)
        nnn_pairs += count_ones(model.NNN_mask[mask_idx] & state)

        # Step B: Off-Diagonal Hopping (NN)
        valid_NN = model.NN_mask[mask_idx] & (~state)
        while valid_NN != 0
            j = trailing_zeros(valid_NN)
            valid_NN &= (valid_NN - 1)
            new_state = state ⊻ ((UInt128(1) << i) | (UInt128(1) << j))
            target_dict[new_state] = get(target_dict, new_state, 0.0) - coeff * model.t1
        end

        # Step B: Off-Diagonal Hopping (NNN)
        valid_NNN = model.NNN_mask[mask_idx] & (~state)
        while valid_NNN != 0
            j = trailing_zeros(valid_NNN)
            valid_NNN &= (valid_NNN - 1)
            new_state = state ⊻ ((UInt128(1) << i) | (UInt128(1) << j))
            target_dict[new_state] = get(target_dict, new_state, 0.0) - coeff * model.t2
        end
    end

    # Finalize Step A: Add diagonal energy contribution
    E_diag = model.V1 * (nn_pairs / 2.0) + model.V2 * (nnn_pairs / 2.0)
    target_dict[state] = get(target_dict, state, 0.0) + coeff * E_diag

    return nothing
end

# 3b. Non-Merging Version (for Path Comparison)
function apply_H_non_merging!(model::HardcoreBosonHamiltonian, state::UInt128, coeff::Float64, target_vec::Vector{Pair{UInt128,Float64}})
    particles = state
    nn_pairs = 0
    nnn_pairs = 0

    while particles != 0
        i = trailing_zeros(particles)
        particles &= (particles - 1)
        mask_idx = i + 1

        # Step A: Diagonal Energy Setup
        nn_pairs += count_ones(model.NN_mask[mask_idx] & state)
        nnn_pairs += count_ones(model.NNN_mask[mask_idx] & state)

        # Step B: Off-Diagonal Hopping (NN)
        valid_NN = model.NN_mask[mask_idx] & (~state)
        while valid_NN != 0
            j = trailing_zeros(valid_NN)
            valid_NN &= (valid_NN - 1)
            new_state = state ⊻ ((UInt128(1) << i) | (UInt128(1) << j))
            push!(target_vec, new_state => -coeff * model.t1)
        end

        # Step B: Off-Diagonal Hopping (NNN)
        valid_NNN = model.NNN_mask[mask_idx] & (~state)
        while valid_NNN != 0
            j = trailing_zeros(valid_NNN)
            valid_NNN &= (valid_NNN - 1)
            new_state = state ⊻ ((UInt128(1) << i) | (UInt128(1) << j))
            push!(target_vec, new_state => -coeff * model.t2)
        end
    end

    # Finalize Step A: Add diagonal energy contribution
    E_diag = model.V1 * (nn_pairs / 2.0) + model.V2 * (nnn_pairs / 2.0)
    push!(target_vec, state => coeff * E_diag)

    return nothing
end

# ==============================================================================
# 4. Task-Based Multi-Threaded DAG Traversal
# ==============================================================================
function expand_H_N_threaded(model::HardcoreBosonHamiltonian, start_state::UInt128, N::Int; threaded=true)
    levels = Vector{Dict{UInt128,Float64}}()
    push!(levels, Dict(start_state => 1.0))

    for n in 1:N
        current_level = collect(levels[n])
        num_states = length(current_level)

        # Determine chunking strategy for tasks
        n_tasks = threaded ? max(1, min(num_states, nthreads() * 4)) : 1
        chunk_size = cld(num_states, n_tasks)

        # Helper to process a chunk
        function process_chunk(start_idx, end_idx)
            local_dict = Dict{UInt128,Float64}()
            sizehint!(local_dict, chunk_size * 10)
            for i in start_idx:end_idx
                state, coeff = current_level[i]
                apply_H_mutating!(model, state, coeff, local_dict)
            end
            return local_dict
        end

        # Execute chunks
        if threaded && n_tasks > 1
            # MAP: Spawn isolated tasks
            tasks = map(1:n_tasks) do task_idx
                Threads.@spawn begin
                    start_idx = (task_idx - 1) * chunk_size + 1
                    end_idx = min(task_idx * chunk_size, num_states)
                    process_chunk(start_idx, end_idx)
                end
            end

            # REDUCE: Fetch results and safely merge
            next_level = Dict{UInt128,Float64}()
            sizehint!(next_level, num_states * 4)
            for t in tasks
                local_dict = fetch(t)
                for (state, coeff) in local_dict
                    next_level[state] = get(next_level, state, 0.0) + coeff
                end
            end
        else
            # Single-threaded execution
            next_level = process_chunk(1, num_states)
        end

        push!(levels, next_level)
    end

    return levels
end

function expand_H_N_unmerged(model::HardcoreBosonHamiltonian, start_state::UInt128, N::Int)
    levels = Vector{Vector{Pair{UInt128,Float64}}}()
    push!(levels, [start_state => 1.0])

    for n in 1:N
        current_level = levels[n]
        next_level = Vector{Pair{UInt128,Float64}}()

        # Simple serial expansion for unmerged paths to avoid vector push contention
        for (state, coeff) in current_level
            apply_H_non_merging!(model, state, coeff, next_level)
        end

        push!(levels, next_level)
    end

    return levels
end

# 3c. Enumeration-Only Version (Recursive DFS)
function enumerate_H_N_recursive(model::HardcoreBosonHamiltonian, state::UInt128, coeff::Float64, depth::Int, callback::Function)
    if depth == 0
        callback(state, coeff)
        return nothing
    end

    particles = state
    nn_pairs = 0
    nnn_pairs = 0

    # We need to collect the next states to branch out recursively
    # Note: To be truly "enumeration only" without storing ALL states, 
    # we just recurse on each generated state.

    while particles != 0
        i = trailing_zeros(particles)
        particles &= (particles - 1)
        mask_idx = i + 1

        # Step A: Diagonal Energy Setup
        nn_pairs += count_ones(model.NN_mask[mask_idx] & state)
        nnn_pairs += count_ones(model.NNN_mask[mask_idx] & state)

        # Step B: Off-Diagonal Hopping (NN)
        valid_NN = model.NN_mask[mask_idx] & (~state)
        while valid_NN != 0
            j = trailing_zeros(valid_NN)
            valid_NN &= (valid_NN - 1)
            new_state = state ⊻ ((UInt128(1) << i) | (UInt128(1) << j))
            enumerate_H_N_recursive(model, new_state, -coeff * model.t1, depth - 1, callback)
        end

        # Step B: Off-Diagonal Hopping (NNN)
        valid_NNN = model.NNN_mask[mask_idx] & (~state)
        while valid_NNN != 0
            j = trailing_zeros(valid_NNN)
            valid_NNN &= (valid_NNN - 1)
            new_state = state ⊻ ((UInt128(1) << i) | (UInt128(1) << j))
            enumerate_H_N_recursive(model, new_state, -coeff * model.t2, depth - 1, callback)
        end
    end

    # Finalize Step A: Add diagonal energy contribution
    E_diag = model.V1 * (nn_pairs / 2.0) + model.V2 * (nnn_pairs / 2.0)
    enumerate_H_N_recursive(model, state, coeff * E_diag, depth - 1, callback)

    return nothing
end

# ==============================================================================
# 5. Test Script Execution
# ==============================================================================
function run_test()
    # --- TOGGLE MULTITHREADING HERE ---
    use_multithreads = false

    println("Julia nthreads: $(nthreads())")
    println("Multithreading enabled in script: $use_multithreads")
    println("Setting up 10x10 Hardcore Boson Model...")
    Lx, Ly = 10, 10
    NN_mask, NNN_mask = generate_2D_square_lattice_masks(Lx, Ly)

    model = HardcoreBosonHamiltonian(1.0, 0.5, 2.0, 1.0, NN_mask, NNN_mask)

    # 4 particles near the center
    function generate_half_filled_state(Lx, Ly)
        state = UInt128(0)
        for y in 0:(Ly-1)
            for x in 0:(Lx-1)
                # Checkerboard: fill site if (x + y) is even
                if (x + y) % 2 == 0
                    idx = y * Lx + x
                    state |= (UInt128(1) << idx)
                end
            end
        end
        return state
    end

    start_state = generate_half_filled_state(10, 10)
    println("Particles: ", count_ones(start_state)) # Should print 50

    # Configuration
    N_steps_merged = 4
    N_steps_unmerged = 4
    N_steps_enum = 1

    println("\n--- COMPARISON: MERGED vs UNMERGED vs ENUMERATION ---")

    # --- MERGED RUN ---
    println("\nRunning expand_H_N with DAG merging ($N_steps_merged steps)...")
    expand_H_N_threaded(model, start_state, 1, threaded=use_multithreads) # Warmup
    t1 = time()
    levels_merged = expand_H_N_threaded(model, start_state, N_steps_merged, threaded=use_multithreads)
    t2 = time()

    # --- UNMERGED RUN ---
    println("Running serial expand_H_N WITHOUT merging ($N_steps_unmerged steps)...")
    t3 = time()
    levels_unmerged = expand_H_N_unmerged(model, start_state, N_steps_unmerged)
    t4 = time()

    # --- ENUMERATION RUN ---
    println("Running recursive state ENUMERATION ($N_steps_enum steps)...")
    path_count = 0
    t5 = time()
    enumerate_H_N_recursive(model, start_state, 1.0, N_steps_enum, (s, c) -> (path_count += 1))
    t6 = time()

    println("\n[MERGED RESULTS]")
    println("Time: ", round(t2 - t1, digits=3), "s")
    for (i, level) in enumerate(levels_merged)
        println("  Level $(i-1): $(length(level)) unique states")
    end

    println("\n[UNMERGED RESULTS]")
    println("Time: ", round(t4 - t3, digits=3), "s")
    for (i, level) in enumerate(levels_unmerged)
        println("  Level $(i-1): $(length(level)) paths")
    end

    println("\n[ENUMERATION RESULTS]")
    println("Time: ", round(t6 - t5, digits=3), "s")
    println("  Paths at Level $N_steps_enum: $path_count")

    # Verification check for Level 1
    if length(levels_merged) >= 2 && length(levels_unmerged) >= 2
        println("\nVerification (Level 1):")
        println("  Merged unique states: ", length(levels_merged[2]))
        println("  Unmerged paths:        ", length(levels_unmerged[2]))

        if length(levels_merged[2]) == length(levels_unmerged[2])
            println("  -> Consistent! (No merging occurs at first step for this state)")
        else
            println("  -> Difference found due to merging at first step.")
        end
    end
end

# Run the simulation directly
run_test()