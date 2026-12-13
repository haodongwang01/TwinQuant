"""Check the plugin environment against its lock and official wheel hashes."""
import argparse
from importlib import metadata
import json
from pathlib import Path
import sys

from verify_official import canonical, sha256, verify_record


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--requirements',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();output=Path(a.output)
    if output.exists():raise FileExistsError(output)
    required={}
    for line in Path(a.requirements).read_text().splitlines():
        if line and not line.startswith(('#',' ','\t')):
            name,version=line.split()[0].split('==',1)
            required[canonical(name)]=version
    installed={canonical(d.metadata['Name']):d.version for d in metadata.distributions()}
    mismatches={k:dict(expected=v,installed=installed.get(k)) for k,v in required.items() if installed.get(k)!=v}
    packages={name:verify_record(metadata.distribution(name)) for name in ('sglang','sglang-kernel','flashinfer-python')}
    report=dict(scope='isolated_cuda_binding_dependency_candidate',environment=sys.prefix,
        lock_sha256=sha256(a.requirements),dependency_mismatches=mismatches,installed=installed,
        official_packages=packages,passed=not mismatches and all(r['passed'] for r in packages.values()),
        production_qualified=False,timing_eligible=False)
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'],dependency_mismatches=mismatches,
        official_failures={k:v['failures'] for k,v in packages.items()})))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
