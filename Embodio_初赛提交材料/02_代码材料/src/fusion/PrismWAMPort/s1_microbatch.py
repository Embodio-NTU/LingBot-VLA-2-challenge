"""Production sample consumption: grouping never changes per-example RNG."""
from s1_logic import generator
from concurrent.futures import ThreadPoolExecutor


def load_microbatch(dataset, stream, config, update):
    samples, generators, decisions, positions = [], [], [], []
    for _ in range(config.microbatch):
        index, ordinal = stream.next()
        gen = generator(config.seed, 'train', ordinal)
        decision = config.decisions(update, gen)
        samples.append(dataset.get(index, gen, bool(decision['photo']), bool(decision['style'])))
        generators.append(gen)
        decisions.append(decision)
        positions.append((index, ordinal))
    return samples, generators, decisions, positions


def encode_microbatch(runtime, samples, generators, decisions, config, profile=None):
    if len(samples) != config.microbatch:
        raise ValueError('Incomplete production microbatch')
    if config.microbatch == 1:
        return runtime.encode(samples[0], generators[0], decisions[0], config)
    from s1_batched import encode_batch
    return encode_batch(runtime, samples, generators, decisions, config, profile)


def iter_microbatches(dataset, stream, config, update, count):
    """At most one CPU batch ahead; never consume beyond this optimizer update.

    Only explicit per-example CPU generators enter the worker. Encoding/CUDA,
    optimizer steps, checkpoint state, and the text cache remain on the caller.
    """
    if not config.cpu_prefetch:
        for _ in range(count):
            yield load_microbatch(dataset,stream,config,update)
        return
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='s1_cpu_load') as pool:
        pending=pool.submit(load_microbatch,dataset,stream,config,update)
        for i in range(count):
            batch=pending.result()
            if i+1<count:
                pending=pool.submit(load_microbatch,dataset,stream,config,update)
            yield batch
