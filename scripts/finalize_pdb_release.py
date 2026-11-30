#!/usr/bin/env python3
"""Finalize a CPbase PDB release from an audit, without modifying source data.

Retain sample IDs. Quarantine remaining broken capped ligands, synchronize the
metadata and clustering table, and validate every serialized structure while
packing it. Requires gemmi and pigz.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
from multiprocessing import Pool
from pathlib import Path
import sqlite3
import subprocess
import tarfile

import gemmi
import audit_pdb_release as audit


def remove_ligands(doc, bad_names):
    for i in reversed(range(len(doc))):
        if doc[i].name in bad_names:
            del doc[i]
    keep_ids = {int(b.name.rsplit('_ligand', 1)[1]) for b in doc if '_ligand' in b.name}
    receptor = next(b for b in doc if b.name.endswith('_receptor'))
    table = receptor.get_mmcif_category('_cpsea_receptor_ligand_map.', raw=True)
    selected, values = [], []
    for i, token in enumerate(table['ligand_ids']):
        kept = [int(x) for x in token.split(',') if int(x) in keep_ids]
        if kept:
            selected.append(i)
            values.append(','.join(map(str, kept)))
    table = {k:[v[i] for i in selected] for k,v in table.items()}
    table['ligand_ids'] = values
    receptor.set_mmcif_category('_cpsea_receptor_ligand_map.', table, raw=True)
    audit.prune_receptor(receptor)
    return bool(keep_ids)


def initialize_validation(database, removed):
    global DB, REMOVED
    DB = sqlite3.connect(f'file:{database}?mode=ro', uri=True)
    REMOVED = removed


def validate_file(path):
    name = path.name.removesuffix('.cif.gz')
    metadata = {row[0]:row[1].split('\t') for row in DB.execute('SELECT id,line FROM metadata WHERE cluster=?',(name,)) if row[0] not in REMOVED}
    raw = path.read_bytes()
    doc = gemmi.cif.read_string(gzip.decompress(raw).decode())
    receptor = doc[name + '_receptor']
    before = receptor.as_string()
    audit.prune_receptor(receptor)
    if receptor.as_string() != before:
        raw = gzip.compress(doc.as_string().encode(), mtime=0)
        doc = gemmi.cif.read_string(gzip.decompress(raw).decode())
    issues, count = audit.check_document(doc, metadata, name)
    if issues:
        raise ValueError(f'{name}: final validation failed: {issues}')
    return path.name, count, raw


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(8*1024*1024):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='legacy CPSea-2 working directory')
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--cluster-table', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new CPbase_PDB release directory')
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    initial = json.loads((args.audit/'summary.json').read_text())
    if initial['missing_clusters'] or initial['extra_clusters']:
        raise ValueError('Structure/metadata cluster membership differs')
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.root
    source = root/'CPSea2.0_PDB'
    inverse = {}
    with (source/'Rescue_CPbasePDB_reindexCluster_map.csv').open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            inverse[f"{row['pdb_id']}_cluster{row['new_cluster']}"] = f"{row['pdb_id']}_cluster{row['old_cluster']}"
    old_bad = defaultdict(set)
    with (root/'CPSea2.0_PDB_BadSample.csv').open() as stream:
        for row in csv.DictReader(stream):
            old_bad[row['data_block'].rsplit('_ligand', 1)[0]].add(int(row['ligand_id']))
    removed, removed_clusters = {}, set()
    database = args.audit/'metadata.sqlite'
    db = sqlite3.connect(database)
    # Retry only unresolved groups, using the corrected backup reconstruction.
    with (args.audit/'findings.jsonl').open() as stream:
        for line in stream:
            item = json.loads(line)
            if item['status'] != 'needs_review':
                continue
            name = item['cluster']
            old_name = inverse.get(name, name)
            backup = root/'CPbasePDB_rescue_structure_backup'/(old_name+'.cif.gz')
            if backup.exists():
                doc = audit.expected_from_backup(backup, name, old_bad[old_name])
            else:
                doc = gemmi.cif.read(str(source/'Clusters_PDB70'/(name+'.cif.gz')))
            audit.normalize_ligand_numbering(doc)
            metadata = {row[0]:row[1].split('\t') for row in db.execute('SELECT id,line FROM metadata WHERE cluster=?',(name,))}
            issues, _ = audit.check_document(doc, metadata, name)
            if any(issue['kind'] != 'ligand_geometry' for issue in issues):
                raise ValueError(f'{name}: cannot safely resolve {issues}')
            bad_names = {issue['id'] for issue in issues}
            removed.update({issue['id']:issue['problems'] for issue in issues})
            if bad_names and not remove_ligands(doc, bad_names):
                removed_clusters.add(name)
                continue
            metadata = {k:v for k,v in metadata.items() if k not in bad_names}
            issues, _ = audit.check_document(doc, metadata, name)
            if issues:
                raise ValueError(f'{name}: repair failed: {issues}')
            with gzip.open(args.audit/'repairs'/(name+'.cif.gz'), 'wt') as output:
                output.write(doc.as_string())
    (args.output/'removed_ligands.json').write_text(json.dumps(removed, indent=2)+'\n')
    (args.output/'removed_clusters.json').write_text(json.dumps(sorted(removed_clusters), indent=2)+'\n')
    count = 0
    with (source/'CPbase_PDB_metadata.tsv').open() as stream, gzip.open(args.output/'CPbase_PDB_metadata.tsv.gz','wt') as output:
        for line in stream:
            if line.split('\t',1)[0] not in removed:
                output.write(line)
                count += 1
    wanted = {r[0] for r in db.execute('SELECT DISTINCT cluster FROM metadata')} - removed_clusters
    groups = defaultdict(list)
    with gzip.open(args.cluster_table, 'rt') as stream:
        cluster_rows = [line.rstrip('\r\n').split('\t') for line in stream]
    all_groups = wanted | removed_clusters
    members = {member for rep, member in cluster_rows}
    renamed_members = 0
    if members != all_groups:
        forward = {old: new for new, old in inverse.items()}
        corrected = [(forward.get(rep, rep), forward.get(member, member))
                     for rep, member in cluster_rows]
        if {member for rep, member in corrected} != all_groups:
            raise ValueError('Clustering table does not match either original or reindexed structures')
        renamed_members = sum(old[1] != new[1] for old, new in zip(cluster_rows, corrected))
        cluster_rows = corrected
    if len({member for rep, member in cluster_rows}) != len(cluster_rows):
        raise ValueError('Duplicate clustering membership')
    for rep, member in cluster_rows:
        if member in wanted:
            groups[rep].append(member)
    represented = {member for group in groups.values() for member in group}
    if represented != wanted:
        raise ValueError(f'Clustering table lacks {len(wanted-represented)} released groups')
    with gzip.open(args.output/'CPbase_PDB_cluster.tsv.gz','wt') as output:
        for rep, members in groups.items():
            if rep not in wanted:
                rep = min(members)
            for member in members:
                output.write(f'{rep}\t{member}\n')
    print(json.dumps({'removed_ligands':len(removed),'removed_groups':len(removed_clusters),'retained_ligands':count,'retained_groups':len(wanted)}), flush=True)
    def paths():
        for name in sorted(wanted):
            fixed = args.audit/'repairs'/(name+'.cif.gz')
            yield fixed if fixed.exists() else source/'Clusters_PDB70'/fixed.name
    archive = args.output/'CPbase_PDB_Structures.tar.gz'
    temporary = archive.with_suffix('.gz.partial')
    n_files = n_ligands = 0
    with temporary.open('xb') as raw_output:
        compressor = subprocess.Popen(['pigz','-p','8','-n','-1','-c'],stdin=subprocess.PIPE,stdout=raw_output)
        try:
            with tarfile.open(fileobj=compressor.stdin, mode='w|') as tar, Pool(args.workers, initialize_validation,(str(database),set(removed))) as pool:
                for filename, number, raw in pool.imap_unordered(validate_file, paths(), chunksize=4):
                    entry = tarfile.TarInfo('Clusters_PDB70/'+filename)
                    entry.size = len(raw)
                    entry.mode = 0o644
                    tar.addfile(entry, io.BytesIO(raw))
                    n_files += 1
                    n_ligands += number
                    if n_files % 10000 == 0:
                        print(json.dumps({'validated_files':n_files,'validated_ligands':n_ligands}),flush=True)
            compressor.stdin.close()
            if compressor.wait() != 0:
                raise RuntimeError('Archive compression failed')
        except BaseException:
            compressor.kill()
            compressor.wait()
            raise
    if n_files != len(wanted) or n_ligands != count:
        raise ValueError('Final structure and metadata counts differ')
    temporary.replace(archive)
    files = {p.name: {'size':p.stat().st_size,'sha256':sha256(p)} for p in args.output.iterdir() if p.is_file()}
    summary = {'renamed_cluster_members':renamed_members,'files':n_files,'ligands':n_ligands,'removed_ligands':len(removed),'removed_groups':len(removed_clusters),'validation_errors':0,'artifacts':files}
    (args.output/'integrity_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

if __name__ == '__main__':
    main()
