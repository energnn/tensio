# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
"""Create ieee118_violated.xiidm with over-voltages on LEVER-CONTROLLABLE buses.

Unlike picking the globally tightest-margin bus (which may have no nearby lever), we stress only
buses a controllable lever can actually pull back below the limit:

  - the two SVC pilot buses (lowered by reducing the secondary voltage control zone target voltage), and
  - controllable-shunt buses where toggling the shunt (section 0 <-> 1) lowers the bus voltage
    by at least 1 kV.

For each, the new high limit is placed between the lever-lowered voltage and the current voltage,
so the bus is in violation at the base point yet clearable by gradient descent.
"""
import os

import pandas as pd
import pypowsybl.network as pn

from tensio.process.objective.levers.preparation import SHUNTS_ID_COLUMN
from tensio.process.objective.simulation import run_simulation

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SRC = os.path.join(_DATA, "networks", "ieee118.xiidm")
OUT = os.path.join(_DATA, "networks", "ieee118_violated.xiidm")
SHUNTS_CSV = os.path.join(_DATA, "config", "controllable_shunts.csv")
SVC_OVER_KV = 1.5      # over-voltage applied at the SVC pilot buses
SHUNT_MIN_DROP_KV = 1.0  # only stress shunt buses a toggle can lower by at least this much
SHUNT_MARGIN_KV = 0.4    # gap kept between the lowered voltage and the new limit


def bus_v(network, bus_id):
    return float(network.get_buses(attributes=["v_mag"]).loc[bus_id, "v_mag"])


base = pn.load(SRC)
run_simulation(base)
shunt_ids = pd.read_csv(SHUNTS_CSV, sep=";")[SHUNTS_ID_COLUMN].tolist()

stress = {}  # voltage_level_id -> new high_voltage_limit

# --- SVC pilot buses: the secondary voltage control zone target gives 1:1 authority over the pilot voltage ---
zones = base.get_extensions("secondaryVoltageControl", "zones")
bbs = base.get_busbar_sections(all_attributes=True)
buses_df = base.get_buses(attributes=["v_mag", "voltage_level_id"])
for bb in zones["bus_ids"]:
    vl = bbs.loc[bb, "voltage_level_id"]
    v = buses_df[buses_df.voltage_level_id == vl]["v_mag"].max()
    stress[vl] = round(v - SVC_OVER_KV, 3)
    print(f"SVC pilot  {vl:6s}: v={v:.3f} -> high_limit={stress[vl]:.3f}")

# --- controllable-shunt buses: keep only those a 0<->1 toggle can lower enough ---
shunts = base.get_shunt_compensators(all_attributes=True).loc[shunt_ids]
for sid, row in shunts.iterrows():
    bus, vl = row["bus_id"], row["voltage_level_id"]
    if not bus or vl in stress:
        continue
    v_now = bus_v(base, bus)
    lowered = v_now
    for section_count in (0, 1):
        n = pn.load(SRC)
        n.update_shunt_compensators(pd.DataFrame({"section_count": [section_count]}, index=[sid]))
        run_simulation(n)
        lowered = min(lowered, bus_v(n, bus))
    if v_now - lowered >= SHUNT_MIN_DROP_KV:
        stress[vl] = round(lowered + SHUNT_MARGIN_KV, 3)
        print(f"shunt {sid:6s} {vl:6s}: v={v_now:.3f} lowered={lowered:.3f} -> high_limit={stress[vl]:.3f}")

# --- apply, save, verify ---
out = pn.load(SRC)
out.update_voltage_levels(id=list(stress), high_voltage_limit=list(stress.values()))
out.save(OUT, format="XIIDM", parameters={"iidm.export.xml.version": "1.15"})
print(f"\nSaved {OUT} with {len(stress)} controllable over-voltage violations.")

check = pn.load(OUT)
run_simulation(check)
b = check.get_buses(attributes=["v_mag", "voltage_level_id"]).merge(
    check.get_voltage_levels(attributes=["high_voltage_limit"]), left_on="voltage_level_id", right_index=True)
n_viol = int((b["v_mag"] > b["high_voltage_limit"]).sum())
print(f"Verification: {n_viol} bus(es) above high limit after reload + load-flow.")
