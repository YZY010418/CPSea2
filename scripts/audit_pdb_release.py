#!/usr/bin/env python3
"""Audit CPbase PDB structures and metadata; requires gemmi.

Checks all capped ligand C-N links, backbone completeness, metadata membership
and length, and the receptor-to-ligand mapping. Optional original repair backups
and ID maps additionally verify postprocessing provenance.
"""
import argparse
from collections import Counter
import csv
import gzip
import json
import math
from multiprocessing import Pool
from pathlib import Path
import sqlite3

import gemmi


def atoms(block):
    table = block.get_mmcif_category('_atom_site.', raw=True)
    residues = {}
    for i, name in enumerate(table['label_atom_id']):
        key = (table['label_asym_id'][i], table['label_seq_id'][i], table['label_comp_id'][i])
        residue = residues.setdefault(key, {'name': table['label_comp_id'][i], 'atoms': {}})
        if name in residue['atoms']:
            raise ValueError(f'duplicate atom {key} {name}')
        xyz = tuple(float(table[c][i]) for c in ('Cartn_x', 'Cartn_y', 'Cartn_z'))
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError('nonfinite coordinates')
        residue['atoms'][name] = xyz
    return residues


def map_rows(block):
    table = block.get_mmcif_category('_cpsea_receptor_ligand_map.', raw=True)
    if not table:
        raise ValueError('missing receptor map')
    return [dict(zip(table, row)) for row in zip(*table.values())]


def check_document(doc, metadata, name):
    issues = []
    receptor = doc.find_block(name + '_receptor')
    if receptor is None:
        raise ValueError('missing receptor block')
    check_bond_references(receptor)
    ligands = {b.name: b for b in doc if '_ligand' in b.name}
    if set(ligands) != set(metadata):
        issues.append({'kind': 'metadata_membership', 'structure_only': sorted(set(ligands)-set(metadata)),
                       'metadata_only': sorted(set(metadata)-set(ligands))})
    ids = {int(k.rsplit('_ligand', 1)[1]) for k in ligands}
    mapped = set()
    referenced = set()
    for row in map_rows(receptor):
        key = (row['label_asym_id'], row['label_seq_id'])
        if key in mapped:
            issues.append({'kind': 'duplicate_map_residue', 'key': key})
        mapped.add(key)
        references = {int(x) for x in row['ligand_ids'].split(',')}
        referenced.update(references)
        if not references <= ids:
            issues.append({'kind': 'dangling_map_ligand', 'key': key, 'ids': sorted(references-ids)})
    if referenced != ids:
        issues.append({'kind': 'ligands_without_receptor', 'ids': sorted(ids-referenced)})
    receptor_keys = {key[:2] for key in atoms(receptor)}
    if receptor_keys != mapped:
        issues.append({'kind': 'receptor_map_coverage', 'unmapped_atoms': sorted(receptor_keys-mapped),
                       'missing_atoms': sorted(mapped-receptor_keys)})
    collisions = []
    for identity, block in ligands.items():
        try:
            check_bond_references(block)
            residues = atoms(block)
        except ValueError as exc:
            issues.append({'kind': 'ligand_geometry', 'id': identity, 'problems': [str(exc)]})
            continue
        if len({key[:2] for key in residues}) != len(residues):
            collisions.append(identity)
        ordered = list(residues.values())
        problems = []
        if not ordered or ordered[0]['name'] != 'ACE' or ordered[-1]['name'] != 'NME':
            problems.append('missing terminal ACE/NME')
        if any(k[0] != 'L' for k in residues):
            problems.append('unexpected ligand chain')
        if identity in metadata and len(ordered)-2 != int(metadata[identity][2]):
            problems.append('metadata length mismatch')
        for index, residue in enumerate(ordered):
            if index == 0:
                required = {'CA', 'C', 'O'}
            elif index == len(ordered) - 1:
                required = {'N', 'CA'}
            else:
                required = {'N', 'CA', 'C', 'O'}
            if not required <= residue['atoms'].keys():
                problems.append(f'missing backbone atoms at {index}')
        for index, (left, right) in enumerate(zip(ordered, ordered[1:])):
            if 'C' not in left['atoms'] or 'N' not in right['atoms']:
                continue
            distance = math.dist(left['atoms']['C'], right['atoms']['N'])
            if not 0.8 <= distance <= 1.8:
                problems.append(f'C-N link {index}:{index+1} = {distance:.4f} A')
        if problems:
            issues.append({'kind': 'ligand_geometry', 'id': identity, 'problems': problems})
    if collisions:
        issues.append({'kind': 'ligand_residue_numbering', 'count': len(collisions)})
    return issues, len(ligands)


def prune_receptor(block):
    """Keep atoms referenced by the map and only bonds with retained endpoints."""
    mapping = block.get_mmcif_category('_cpsea_receptor_ligand_map.', raw=True)
    keep = set(zip(mapping['label_asym_id'], mapping['label_seq_id']))
    table = block.get_mmcif_category('_atom_site.', raw=True)
    selected = [i for i, key in enumerate(zip(table['label_asym_id'], table['label_seq_id'])) if key in keep]
    block.set_mmcif_category('_atom_site.', {k:[v[i] for i in selected] for k,v in table.items()}, raw=True)
    conn = block.get_mmcif_category('_struct_conn.', raw=True)
    if conn:
        selected = [i for i in range(len(next(iter(conn.values()))))
                    if all((conn[p+'_label_asym_id'][i], conn[p+'_label_seq_id'][i]) in keep for p in ('ptnr1','ptnr2'))]
        block.set_mmcif_category('_struct_conn.', {k:[v[i] for i in selected] for k,v in conn.items()}, raw=True)


def check_bond_references(block):
    conn = block.get_mmcif_category('_struct_conn.', raw=True)
    if not conn:
        return
    table = block.get_mmcif_category('_atom_site.', raw=True)
    present = set(zip(table['label_asym_id'], table['label_seq_id'], table['label_comp_id'], table['label_atom_id']))
    for partner in ('ptnr1', 'ptnr2'):
        prefix = partner + '_label_'
        for key in zip(*(conn[prefix+c] for c in ('asym_id','seq_id','comp_id','atom_id'))):
            if key not in present:
                raise ValueError(f'{block.name}: explicit bond references absent atom {key}')


def prepare_rescue_text(text):
    """Synchronize receptor atoms/bonds and cap IDs after legacy ligand removal."""
    doc = gemmi.cif.read_string(text)
    normalize_ligand_numbering(doc)
    for block in doc:
        if block.name.endswith('_receptor'):
            prune_receptor(block)
            check_bond_references(block)
    return doc.as_string()


def expected_from_backup(path, name, bad_ids):
    """Rebuild the intended postprocessing result from untouched original rows."""
    doc = gemmi.cif.read(str(path))
    old_ligands = sorted(int(b.name.rsplit('_ligand',1)[1]) for b in doc if '_ligand' in b.name)
    kept = [i for i in old_ligands if i not in bad_ids]
    renumber = {old: new for new, old in enumerate(kept, 1)}
    for block_name in [b.name for b in doc]:
        block = doc[block_name]
        if '_ligand' in block.name:
            old_id = int(block.name.rsplit('_ligand',1)[1])
            if old_id not in renumber:
                del doc[next(i for i, b in enumerate(doc) if b.name == block_name)]
                continue
            block.name = f'{name}_ligand{renumber[old_id]}'
        else:
            block.name = f'{name}_receptor'
            table = block.get_mmcif_category('_cpsea_receptor_ligand_map.', raw=True)
            selected = []
            values = []
            for i, token in enumerate(table['ligand_ids']):
                new_ids = [renumber[int(x)] for x in token.split(',') if int(x) in renumber]
                if new_ids:
                    selected.append(i)
                    values.append(','.join(map(str, new_ids)))
            table = {k:[v[i] for i in selected] for k,v in table.items()}
            table['ligand_ids'] = values
            block.set_mmcif_category('_cpsea_receptor_ligand_map.', table, raw=True)
            prune_receptor(block)

    return doc


def init_worker(database, backup, inverse, bad, repairs):
    global DB, BACKUP, INVERSE, BAD, REPAIRS
    DB = sqlite3.connect(f'file:{database}?mode=ro', uri=True)
    BACKUP, INVERSE, BAD, REPAIRS = backup, inverse, bad, repairs


def normalize_ligand_numbering(doc):
    """Give caps and core distinct residue IDs, updating explicit bonds too."""
    changed = 0
    for block in doc:
        if '_ligand' not in block.name:
            continue
        table = block.get_mmcif_category('_atom_site.', raw=True)
        keys = list(zip(table['label_asym_id'], table['label_seq_id'], table['label_comp_id']))
        unique = list(dict.fromkeys(keys))
        if len({k[:2] for k in unique}) == len(unique):
            continue
        numbers = {key: str(i) for i, key in enumerate(unique, 1)}
        conn = block.get_mmcif_category('_struct_conn.', raw=True)
        if conn:
            for partner in ('ptnr1', 'ptnr2'):
                prefix = partner + '_label_'
                for i, old in enumerate(conn[prefix+'seq_id']):
                    key = (conn[prefix+'asym_id'][i], old, conn[prefix+'comp_id'][i])
                    conn[prefix+'seq_id'][i] = numbers[key]
                    auth = partner + '_auth_seq_id'
                    if auth in conn:
                        conn[auth][i] = numbers[key]
            block.set_mmcif_category('_struct_conn.', conn, raw=True)
        for column in ('label_seq_id', 'auth_seq_id'):
            table[column] = [numbers[key] for key in keys]
        block.set_mmcif_category('_atom_site.', table, raw=True)
        changed += 1
    return changed


def inspect_file(path):
    name = path.name.removesuffix('.cif.gz').removesuffix('.cif')
    try:
        metadata = {row[0]: row[1].split('\t') for row in DB.execute('SELECT id,line FROM metadata WHERE cluster=?',(name,))}
        doc = gemmi.cif.read(str(path))
        issues, count = check_document(doc, metadata, name)
        original_name = INVERSE.get(name, name)
        backup = BACKUP / (original_name + '.cif.gz') if BACKUP else None
        expected = doc
        if backup and backup.exists():
            expected = expected_from_backup(backup, name, BAD.get(original_name, set()))
            old_receptor = doc[name+'_receptor']
            new_receptor = expected[name+'_receptor']
            if map_rows(old_receptor) != map_rows(new_receptor):
                issues.append({'kind':'postprocess_map_diff'})
            if set(atoms(old_receptor)) != set(atoms(new_receptor)):
                issues.append({'kind':'postprocess_receptor_diff'})
            for b in expected:
                current = doc.find_block(b.name)
                if current is None or (not b.name.endswith('_receptor') and atoms(b) != atoms(current)):
                    issues.append({'kind':'postprocess_ligand_diff','id':b.name})
        if issues and REPAIRS:
            normalize_ligand_numbering(expected)
            expected_issues, _ = check_document(expected, metadata, name)
            if expected_issues:
                issues.append({'kind':'repair_validation', 'issues':expected_issues})
            else:
                output = REPAIRS / path.name
                temporary = output.with_suffix(output.suffix+'.partial')
                with gzip.open(temporary, 'wt', compresslevel=6) as stream:
                    stream.write(expected.as_string())
                with gzip.open(temporary, 'rt') as stream:
                    verified, _ = check_document(gemmi.cif.read_string(stream.read()), metadata, name)
                if verified:
                    raise ValueError(f'repaired output failed: {verified}')
                temporary.replace(output)
                return name, count, issues, 'repaired'
        return name, count, issues, 'needs_review' if issues else 'ok'
    except Exception as exc:
        return name, 0, [{'kind':'exception','message':str(exc)}], 'needs_review'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--structures',type=Path,required=True)
    p.add_argument('--metadata',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--backup',type=Path)
    p.add_argument('--cluster-map',type=Path)
    p.add_argument('--bad-ligands',type=Path)
    p.add_argument('--repair',action='store_true')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--resume-completed',action='store_true',help='Keep completed findings and skip their files')
    p.add_argument('--reuse-index',action='store_true',help='Reuse a completed metadata index in output')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=args.reuse_index)
    database=args.output/'metadata.sqlite'
    with sqlite3.connect(database) as db:
        if not args.reuse_index:
            db.execute('CREATE TABLE metadata(id TEXT PRIMARY KEY, cluster TEXT, line TEXT)')
            batch=[]
            opener=gzip.open if args.metadata.suffix=='.gz' else open
            with opener(args.metadata,'rt') as stream:
                for line in stream:
                    line=line.rstrip('\r\n'); identity=line.split('\t',1)[0]
                    batch.append((identity,identity.rsplit('_ligand',1)[0],line))
                    if len(batch)>=10000:
                        db.executemany('INSERT INTO metadata VALUES (?,?,?)',batch);batch=[]
                db.executemany('INSERT INTO metadata VALUES (?,?,?)',batch)
            db.execute('CREATE INDEX cluster_idx ON metadata(cluster)')
        metadata_count=db.execute('SELECT count(*) FROM metadata').fetchone()[0]
        wanted={r[0] for r in db.execute('SELECT DISTINCT cluster FROM metadata')}
    print(json.dumps({'metadata_rows':metadata_count,'clusters':len(wanted)}),flush=True)
    inverse = {}
    bad = {}
    if args.cluster_map:
        with args.cluster_map.open() as stream:
            for row in csv.DictReader(stream,delimiter='\t'):
                inverse[f"{row['pdb_id']}_cluster{row['new_cluster']}"]=f"{row['pdb_id']}_cluster{row['old_cluster']}"
    if args.bad_ligands:
        with args.bad_ligands.open() as stream:
            for row in csv.DictReader(stream):
                name=row['data_block'].rsplit('_ligand',1)[0]
                bad.setdefault(name,set()).add(int(row['ligand_id']))
    repairs=args.output/'repairs' if args.repair else None
    if repairs: repairs.mkdir(exist_ok=args.reuse_index)
    totals = Counter()
    kinds = Counter()
    seen = set()
    findings = args.output/'findings.jsonl'
    if args.resume_completed:
        with findings.open() as stream:
            for line in stream:
                record = json.loads(line)
                seen.add(record['cluster'])
                totals['files'] += 1
                totals[record['status']] += 1
                kinds.update(issue['kind'] for issue in record['issues'])
        with sqlite3.connect(database) as db:
            totals['ligands'] = sum(count for name, count in db.execute(
                'SELECT cluster,count(*) FROM metadata GROUP BY cluster') if name in seen)
        print(json.dumps({'resuming':dict(totals)}),flush=True)
    def pending_paths():
        for path in args.structures.glob('*.cif.gz'):
            if path.name.removesuffix('.cif.gz') not in seen:
                yield path
    mode = 'a' if args.resume_completed else 'w'
    with findings.open(mode) as stream, Pool(args.workers,init_worker,(str(database),args.backup,inverse,bad,repairs)) as pool:
        for name,count,issues,status in pool.imap_unordered(inspect_file,pending_paths(),chunksize=16):
            seen.add(name)
            totals['files'] += 1
            totals['ligands'] += count
            totals[status] += 1
            kinds.update(i['kind'] for i in issues)
            stream.write(json.dumps({'cluster': name, 'status': status, 'issues': issues}) + '\n')
            stream.flush()
            if totals['files']%10000==0: print(json.dumps(dict(totals)),flush=True)
    summary=dict(totals,metadata_rows=metadata_count,issue_counts=dict(kinds),missing_clusters=sorted(wanted-seen),extra_clusters=sorted(seen-wanted))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

if __name__=='__main__': main()
