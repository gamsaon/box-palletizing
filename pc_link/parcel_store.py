"""Versioned object snapshots. No ROS, camera or controller dependencies."""
import hashlib
import ipaddress
import json
import math
import re
import sqlite3
from pathlib import Path

MAX_BYTES = 32768
LIVE_ZONES = frozenset((2, 4))
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
LABELS = {"UNKNOWN", "NORMAL", "HEAVY", "FRAGILE"}
TYPES = re.compile(r"B[1-6]|C[1-4]|H[1-3]|UNKNOWN")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":"))


def decode(text):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            check(k not in result, "duplicate JSON key")
            result[k] = v
        return result

    def invalid(_):
        raise ValueError("non-finite JSON number")

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def ip(value):
    addr = ipaddress.IPv4Address(value)
    check(not (addr.is_unspecified or addr.is_multicast or addr.is_reserved), "expected unicast IPv4")
    return str(addr)


def number(value):
    return type(value) in (float, int) and abs(value) < 1e12 and math.isfinite(value)


def vector(value, length):
    return isinstance(value, list) and len(value) == length and all(map(number, value))


def observation(o):
    fields = {"zone", "confirmed_ns", "posture", "status", "frame", "xy_mm", "axis_base",
              "dims_mm", "height_mm", "method"}
    check(isinstance(o, dict) and o.keys() == fields, "invalid observation fields")
    check(type(o["zone"]) is int and 1 <= o["zone"] <= 4, "invalid zone")
    check(o["frame"] == "base_link" and vector(o["xy_mm"], 2), "invalid NERO coordinates")
    check(vector(o["axis_base"], 2) and math.isclose(math.hypot(*o["axis_base"]), 1, abs_tol=1e-5),
          "invalid closing axis")
    check(o["posture"] in ("upright_cuboid", "lying_cuboid", "upright_cylinder", "lying_cylinder",
                            "upright_hexagonal_prism", "lying_hexagonal_prism"), "invalid posture")
    check(isinstance(o["method"], str) and ID.fullmatch(o["method"]), "invalid method")
    check(o["status"] in ("matched", "measured_only", "estimated"), "incomplete observation")
    if o["status"] == "estimated":
        check(o["dims_mm"] is None and o["height_mm"] is None, "estimates cannot be measurements")
    else:
        dims, h = o["dims_mm"], o["height_mm"]
        check((vector(dims, 2) or vector(dims, 3)) and min(dims) > 0, "invalid dimensions")
        check(number(h) and h > 0, "invalid measured height")


def envelope(packet, kinds, limit=6):
    check(isinstance(packet, dict) and packet.keys() ==
          {"v", "from_ip", "to_ip", "batch", "revision", "kind", "objects"}, "invalid envelope")
    check(type(packet["v"]) is int and packet["v"] == 1, "incompatible protocol")
    for key in ("from_ip", "to_ip"):
        value = packet[key]
        check(isinstance(value, str) and ip(value) == value, "invalid IP")
    check(isinstance(packet["batch"], str) and ID.fullmatch(packet["batch"]), "invalid batch")
    check(type(packet["revision"]) is int and 1 <= packet["revision"] < 2**63, "invalid revision")
    check(packet["kind"] in kinds, "invalid kind")
    rows = packet["objects"]
    check(isinstance(rows, list) and 1 <= len(rows) <= limit, "invalid object count")
    return rows


def validate(packet, *, pair=False):
    rows = envelope(packet, ("grid",) if pair else ("grid", "replay", "manual"))
    ids, zones = set(), set()
    for row in rows:
        fields = {"id", "type", "height", "pose", "location", "label"}
        if packet["kind"] != "manual":
            fields.add("observation")
        check(isinstance(row, dict) and row.keys() == fields, "invalid object fields")
        for key in ("id", "location"):
            check(isinstance(row[key], str) and ID.fullmatch(row[key]), "invalid " + key)
        check(row["id"] not in ids, "duplicate object ID")
        ids.add(row["id"])
        typ = row["type"]
        check(isinstance(typ, str) and TYPES.fullmatch(typ), "invalid type")
        check(isinstance(row["label"], str) and row["label"] in LABELS, "invalid label")
        h = row["height"]
        check(h is None or (number(h) and h > 0), "invalid height")
        pose = row["pose"]
        if pose is not None:
            check(isinstance(pose, dict) and pose.keys() == {"x", "y", "z", "yaw"} and
                  all(number(v) for v in pose.values()), "invalid pose")
        if "observation" in row:
            check(row["location"] == "TABLE" and pose is None and row["label"] == "UNKNOWN",
                  "grid cannot claim inspection or a world pose")
            o = row["observation"]
            observation(o)
            check(o["zone"] not in zones, "duplicate zone")
            zones.add(o["zone"])
            ns = o["confirmed_ns"]
            check((type(ns) is int and 0 < ns < 2**63) or
                  (packet["kind"] == "replay" and ns is None), "invalid confirmation timestamp")
            family = {"B": "cuboid", "C": "cylinder", "H": "hexagonal_prism"}.get(typ[0])
            check(family and o["posture"].endswith("_" + family), "type/posture mismatch")
            if o["dims_mm"] is not None:
                dims = o["dims_mm"]
                check(len(dims) == (3 if family == "cuboid" else 2), "dimension count mismatch")
                index = 0 if family != "cuboid" and o["posture"].startswith("lying") else -1
                check(o["height_mm"] == dims[index], "height does not match posture")
    if pair:
        check(zones == LIVE_ZONES, "pair must include zones 2 and 4")
    elif packet["kind"] != "manual":
        check(zones == {1, 2, 3, 4}, "grid must include all four zones")
    text = encode(packet)
    check(len(text) <= MAX_BYTES, "message too large")
    return text


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def connect_writable(path):
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=2)
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    return db


def open_store(path):
    db = connect_writable(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS deliveries(
            seq INTEGER PRIMARY KEY, from_ip TEXT NOT NULL, to_ip TEXT NOT NULL,
            batch TEXT NOT NULL, revision INTEGER NOT NULL, kind TEXT NOT NULL,
            received_utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
            sha256 TEXT NOT NULL, payload TEXT NOT NULL,
            UNIQUE(from_ip,to_ip,batch,revision));
        CREATE TABLE IF NOT EXISTS objects(
            delivery INTEGER REFERENCES deliveries(seq) NOT NULL,
            object_id TEXT NOT NULL, type TEXT NOT NULL, height_mm REAL,
            location TEXT NOT NULL, label TEXT NOT NULL, data TEXT NOT NULL,
            PRIMARY KEY(delivery,object_id));
        CREATE VIEW IF NOT EXISTS latest_objects AS
            SELECT d.from_ip,d.to_ip,d.batch,d.revision,d.received_utc,d.kind,o.*
            FROM objects o JOIN deliveries d ON o.delivery=d.seq
            WHERE NOT EXISTS (SELECT 1 FROM deliveries newer
                WHERE newer.from_ip=d.from_ip AND newer.to_ip=d.to_ip AND newer.batch=d.batch
                AND newer.revision>d.revision);
    """)
    return db


def store(db, packet, *, pair=False):
    """ACK only after the entire snapshot has been committed."""
    text = validate(packet, pair=pair)
    digest = sha(text)
    key = packet["from_ip"], packet["to_ip"], packet["batch"]
    revision = packet["revision"]
    with db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute(
            "SELECT sha256 FROM deliveries WHERE from_ip=? AND to_ip=? AND batch=? AND revision=?",
            (*key, revision)).fetchone()
        if existing:
            return "duplicate" if existing[0] == digest else "conflict"
        if db.execute("SELECT 1 FROM deliveries WHERE from_ip=? AND to_ip=? AND batch=? AND revision>?",
                      (*key, revision)).fetchone():
            return "stale"
        cursor = db.execute(
            "INSERT INTO deliveries(from_ip,to_ip,batch,revision,kind,sha256,payload) VALUES(?,?,?,?,?,?,?)",
            (*key, revision, packet["kind"], digest, text))
        db.executemany("INSERT INTO objects VALUES(?,?,?,?,?,?,?)", [
            (cursor.lastrowid, o["id"], o["type"], o["height"], o["location"], o["label"], encode(o))
            for o in packet["objects"]])
    return "stored"


def history(path, batch=None):
    """Stream snapshots in commit order without creating a database."""
    db = sqlite3.connect(Path(path).expanduser().resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for utc, payload, checksum in db.execute(
                "SELECT received_utc,payload,sha256 FROM deliveries WHERE ? IS NULL OR batch=? ORDER BY seq",
                (batch, batch)):
            check(sha(payload) == checksum, "stored digest mismatch")
            yield {"received_utc": utc, "sha256": checksum, **decode(payload)}
    finally:
        db.close()
