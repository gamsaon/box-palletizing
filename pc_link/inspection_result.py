"""Join a confirmed label to one supply ID. No robot or camera interfaces."""
from pathlib import Path
import re
import sqlite3

from grid_adapter import BOX_EDGES, ROUND_EDGES
from parcel_store import (ID, MAX_BYTES, check, connect_writable, decode, encode,
                          envelope, sha, validate, vector)

LABELS = {"N": "NORMAL", "H": "HEAVY", "F": "FRAGILE"}
NOMINAL = {code: list(dims) for code, dims in ROUND_EDGES.items()}
for code, edges in BOX_EDGES.items():
    sides = [team for _, team in edges]
    # B4 and B6 have a square base. BOX_EDGES lists distinct vertical edges.
    NOMINAL[code] = sides if len(sides) == 3 else [sides[0], *sides]


def source_object(path, local_ip, batch, object_id, source_ip=None, source_revision=None):
    """Look in one latest supply snapshot. Never guess by list order or shape."""
    uri = Path(path).expanduser().resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    try:
        rows = db.execute("""
            SELECT from_ip, to_ip, revision, kind, sha256, payload FROM deliveries
            WHERE batch=? AND kind IN ('grid','replay')
              AND ((? IS NULL AND to_ip=?) OR from_ip=?)
              AND (? IS NULL OR revision=?)
            ORDER BY revision DESC""",
            (batch, source_ip, local_ip, source_ip, source_revision, source_revision))
        row = rows.fetchone()
        check(row is not None, "no matching supply batch in the inspection inbox")
        sender, receiver, rev, kind, digest, payload = row
        check(all(other[:2] == row[:2] for other in rows),
              "ambiguous supply endpoints, select --source-ip or a separate inbox")
    finally:
        db.close()
    check(sha(payload) == digest, "supply digest mismatch")
    packet = decode(payload)
    # Both source formats can be read back by ID. The legacy receiver
    # still accepts a four-zone grid only, unless explicitly in pair mode.
    rows = packet.get("objects") if isinstance(packet, dict) else None
    pair = kind == "grid" and isinstance(rows, list) and len(rows) == 2
    check(validate(packet, pair=pair) == payload, "noncanonical supply snapshot")
    check((packet["from_ip"], packet["to_ip"], packet["batch"], packet["revision"],
           packet["kind"]) == (sender, receiver, batch, rev, kind), "supply index mismatch")
    item = next((o for o in packet["objects"] if o["id"] == object_id), None)
    check(item is not None, "ID not in selected supply snapshot, check batch and source revision")
    return item, dict(kind=kind, revision=rev, sha256=digest, posture=item["observation"]["posture"])


def result(args, decision):
    """An explicit manual label or a confirmed output of label_decision.py."""
    check(isinstance(decision, dict) and set(decision) <=
          {"batch", "id", "status", "label", "plate", "reason"}, "invalid decision fields")
    check(decision.get("batch", args.batch) == args.batch, "decision batch mismatch")
    name = decision.get("id", args.id)
    check(isinstance(name, str) and ID.fullmatch(name), "include id in decision or pass --id")
    check(args.id is None or name == args.id, "decision ID mismatch")
    plate = decision.get("plate", args.plate)
    check(args.plate is None or plate == args.plate, "plate mismatch")
    check(plate is None or (type(plate) is int and 1 <= plate <= 3), "invalid physical plate")
    check(decision.get("status") == "confirmed", "decision is not confirmed")
    label = decision.get("label")
    check(isinstance(label, str), "missing classification")
    label = label.strip().upper()
    code = next((k for k, v in LABELS.items() if label in (k, v)), None)
    check(code is not None, "label must be N, H, F, NORMAL, HEAVY or FRAGILE")
    item, source = source_object(args.db, args.local_ip, args.batch, name,
                                 args.source_ip, args.source_revision)
    measured = item["observation"]["dims_mm"]
    model = item["type"]
    # The supply orientation and NERO coordinates cannot establish the pose at Panda.
    return dict(id=name, type=model, status="confirmed", label=LABELS[code], label_code=code,
                size_mm=measured if measured is not None else NOMINAL[model],
                size_source="measured" if measured is not None else "catalogue",
                nominal_mm=NOMINAL[model], source=source, pose=None, height=None,
                location=None if plate is None else f"PLATE_{plate}")


def validate_result(packet):
    row, = envelope(packet, ("inspection",), limit=1)
    fields = {"id", "type", "status", "label", "label_code", "size_mm", "size_source",
              "nominal_mm", "source", "pose", "height", "location"}
    check(isinstance(row, dict) and row.keys() == fields, "invalid classification fields")
    check(isinstance(row["id"], str) and ID.fullmatch(row["id"]), "invalid object ID")
    check(row["status"] == "confirmed" and row["label_code"] in LABELS and
          LABELS[row["label_code"]] == row["label"], "unconfirmed or inconsistent label")
    model = row["type"]
    check(model in NOMINAL and row["nominal_mm"] == NOMINAL[model], "invalid catalogue size")
    size = row["size_mm"]
    check(vector(size, len(NOMINAL[model])) and min(size) > 0, "invalid size_mm")
    check(row["size_source"] == "measured" or
          (row["size_source"] == "catalogue" and size == NOMINAL[model]), "invalid size source")
    check(row["location"] in (None, "PLATE_1", "PLATE_2", "PLATE_3") and
          row["pose"] is None and row["height"] is None, "invalid handoff location")
    src = row["source"]
    check(isinstance(src, dict) and src.keys() == {"kind", "revision", "sha256", "posture"},
          "invalid supply fields")
    family = {"B": "cuboid", "H": "hexagonal_prism", "C": "cylinder"}[model[0]]
    check(src["posture"] in ("upright_" + family, "lying_" + family), "invalid supply posture")
    check(src["kind"] in ("grid", "replay") and type(src["revision"]) is int and
          1 <= src["revision"] < 2**63 and isinstance(src["sha256"], str) and
          re.fullmatch("[0-9a-f]{64}", src["sha256"]), "invalid supply reference")
    text = encode(packet)
    check(len(text) <= MAX_BYTES, "message too large")
    return text


def open_results(path):
    db = connect_writable(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS inspection_results(
            seq INTEGER PRIMARY KEY, from_ip TEXT NOT NULL, to_ip TEXT NOT NULL,
            batch TEXT NOT NULL, object_id TEXT NOT NULL, revision INTEGER NOT NULL,
            type TEXT NOT NULL, size_mm TEXT NOT NULL, size_source TEXT NOT NULL,
            label TEXT NOT NULL, label_code TEXT NOT NULL, location TEXT,
            source_kind TEXT NOT NULL, source_revision INTEGER NOT NULL,
            received_utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
            sha256 TEXT NOT NULL, payload TEXT NOT NULL,
            UNIQUE(from_ip,to_ip,batch,object_id,revision));
        CREATE VIEW IF NOT EXISTS latest_results AS
          SELECT r.* FROM inspection_results r WHERE NOT EXISTS (
            SELECT 1 FROM inspection_results n WHERE n.from_ip=r.from_ip AND n.to_ip=r.to_ip
              AND n.batch=r.batch AND n.object_id=r.object_id AND n.revision>r.revision);
    """)
    return db


def save_result(db, packet):
    text = validate_result(packet)
    digest = sha(text)
    obj = packet["objects"][0]
    key = (packet["from_ip"], packet["to_ip"], packet["batch"], obj["id"])
    rev = packet["revision"]
    with db:
        db.execute("BEGIN IMMEDIATE")
        old = db.execute("""
            SELECT revision,sha256,payload FROM inspection_results
            WHERE from_ip=? AND to_ip=? AND batch=? AND object_id=?
            ORDER BY revision DESC LIMIT 1""", key).fetchone()
        if old:
            if rev < old[0]:
                return "stale"
            if rev == old[0]:
                return "duplicate" if digest == old[1] else "conflict"
            # Correcting a classification cannot silently switch the source object.
            if obj["source"] != decode(old[2])["objects"][0]["source"]:
                return "conflict"
        db.execute("""
            INSERT INTO inspection_results(from_ip,to_ip,batch,object_id,revision,
                type,size_mm,size_source,label,label_code,location,source_kind,source_revision,
                sha256,payload) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (*key, rev, obj["type"], encode(obj["size_mm"]), obj["size_source"],
             obj["label"], obj["label_code"], obj["location"], obj["source"]["kind"],
             obj["source"]["revision"], digest, text))
    return "stored"


def read_results(path, batch=None, all_revisions=False):
    table = "inspection_results" if all_revisions else "latest_results"
    db = sqlite3.connect(Path(path).expanduser().resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for utc, text, checksum in db.execute(
                f"SELECT received_utc,payload,sha256 FROM {table} WHERE ? IS NULL OR batch=? ORDER BY seq",
                (batch, batch)):
            check(sha(text) == checksum, "stored result digest mismatch")
            packet = decode(text)
            validate_result(packet)
            yield dict(received_utc=utc, sha256=checksum, **packet)
    finally:
        db.close()
