"""Audit the independent official environment without importing GPU runtimes.

Run with its Python in isolated mode (-I). Installed file hashes prove package
integrity, not which libraries a future model worker actually loads.
"""
import argparse
import base64
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import re
import sys


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def verify_record(distribution):
    """Check wheel RECORD hashes; retain missing and changed files as failures."""
    files = distribution.files
    if not files:
        return dict(passed=False, files={}, failures=['missing wheel RECORD'])
    checked, failures = {}, []
    for item in files:
        if item.hash is None:
            continue
        name = str(item)
        path = Path(distribution.locate_file(item))
        if item.hash.mode != 'sha256':
            failures.append(f'{name}: unsupported RECORD hash')
        elif not path.is_file():
            failures.append(f'{name}: missing')
        else:
            actual = sha256(path)
            expected = base64.urlsafe_b64decode(item.hash.value + '===').hex()
            checked[name] = actual
            if actual != expected:
                failures.append(f'{name}: modified')
    if not checked:
        failures.append('no hashed files checked')
    return dict(passed=not failures, files=checked, failures=failures)


def inspect_environment(lock_path):
    lock = Path(lock_path)
    required = {}
    for line in lock.read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            requirement = line.split()[0]
            name, version = requirement.split('==', 1)
            required[canonical(name)] = version
    installed = {canonical(dist.metadata['Name']): dist.version
                 for dist in metadata.distributions()}
    plugins = [dict(name=ep.name, value=ep.value)
               for ep in metadata.entry_points(group='sglang.srt.plugins')]
    checks = dict(
        isolated_python=bool(sys.flags.isolated),
        separate_environment=sys.prefix != sys.base_prefix,
        python_311=sys.version_info[:2] == (3, 11),
        dependencies_match=all(installed.get(name) == version
                               for name, version in required.items()),
        twinquant_distribution_absent=not any('twinquant' in name for name in installed),
        twinquant_import_absent=util.find_spec('twinquant') is None,
        twinquant_plugin_absent=not any('twinquant' in (ep['name'] + ep['value']).lower()
                                       for ep in plugins),
    )
    packages = {}
    for name in ('sglang', 'sglang-kernel', 'flashinfer-python'):
        try:
            packages[name] = verify_record(metadata.distribution(name))
        except metadata.PackageNotFoundError:
            packages[name] = dict(passed=False, files={}, failures=['not installed'])
    checks['official_package_integrity'] = all(p['passed'] for p in packages.values())
    return dict(passed=all(checks.values()), checks=checks,
                environment_prefix=sys.prefix, python_executable=sys.executable,
                environment_sha256=hashlib.sha256(json.dumps(installed, sort_keys=True).encode()).hexdigest(),
                requirements_sha256=sha256(lock), installed=installed, plugins=plugins,
                dependency_mismatches={name:dict(expected=version, installed=installed.get(name))
                    for name, version in required.items() if installed.get(name) != version},
                official_packages=packages, worker_execution_verified=False,
                timing_eligible=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--requirements', default=str(Path(__file__).with_name('requirements.lock')))
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = inspect_environment(args.requirements)
    Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(passed=report['passed'], checks=report['checks'])))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
