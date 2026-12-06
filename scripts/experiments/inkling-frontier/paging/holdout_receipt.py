"""Summarize only closed, authenticated paired cohorts; never print prompts or replies."""
import argparse
import json
from pathlib import Path

from holdout_gate import check
from index_timing import digest, require

# Four dossiers x six requests; then five each; seven code + seven two-turn tools.
COHORTS = {'1': 24, '2': 30, '3': 30, 'workflows': 21}


def disposition(cohort, paired):
    if paired['critical_losses']:
        return 'stopped: new critical loss'
    if cohort != 'workflows':
        return 'incomplete: additional cohorts required'
    if paired['baseline_passing_retrieval_units'] < 60 or paired['unit_lower_bound'] <= -.05:
        return 'stopped: noninferiority not established'
    return 'passed: paired quality only'


def receipt(directory):
    total = 0
    rows = []
    outcome = 'incomplete: no closed pair'
    for cohort, size in COHORTS.items():
        summary = directory / f'paired-{cohort}.json'
        if not summary.exists():
            break
        paired = json.loads(summary.read_bytes())
        total += size
        require(paired['pairs'] == total and len(paired['cases']) == total,
                'Wrong cumulative pair count: ' + cohort)
        arms = {}
        for arm in ('control', 'candidate'):
            path = directory / f'{cohort}-{arm}'
            activation = check(path, arm)
            require(activation == json.loads((path / 'activation.json').read_bytes()), 'Activation receipt changed')
            measurements = path / ('workflows.jsonl' if cohort == 'workflows' else 'requests.jsonl')
            require(len(measurements.read_bytes().splitlines()) == size, 'Incomplete arm: ' + str(path))
            arms[arm] = dict(**activation, requests_sha256=digest(measurements),
                             run_sha256=digest(path / 'run.json'), server_log_sha256=digest(path / 'server.log'))
        rows.append(dict(cohort=cohort, paired_sha256=digest(summary), arms=arms,
                         critical_losses=len(paired['critical_losses']), **{k: paired[k] for k in (
                             'pairs', 'control_pass', 'candidate_pass', 'baseline_passing_retrieval_units',
                             'independent_units', 'unit_lower_bound', 'dossier_units', 'dossier_sensitivity_lower_bound')}))
        outcome = disposition(cohort, paired)
        if outcome.startswith('stopped'):
            break
    return dict(result=outcome, cumulative_cohorts=rows, release_qualified=False,
                scope='Retrieval, code and tools only to the last closed cohort. No balanced latency claim.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('holdout', type=Path)
    result = receipt(cli.parse_args().holdout)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(2 if result['result'].startswith('incomplete') else 0)
