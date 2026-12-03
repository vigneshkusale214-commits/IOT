# Campus IoT Motor Node Operating & Sensor Fault Specs
- Voltage spike critical limit: any node with Vds peak above 100.0 V exceeds IRF540N rating and must be marked CRITICAL for TVS clamp inspection.
- Inductive ringing warning band: Vds peak between 85.0 V and 100.0 V requires WARNING maintenance scheduling to prevent gate/drain breakdown.
- Temperature fault thresholds: enclosure or heatsink temperature above 85.0 C is CRITICAL thermal fault; 75.0 C to 85.0 C is WARNING derating zone.
- Supply bus brownout limit: 24 V motor rail dropping below 18.0 V indicates brownout fault and risk of incomplete MOSFET gate drive.
- Missing sensor policy: any record with omitted bus_v/vds_peak_v/temp_c keys, null, NaN, Inf, or boolean values must be quarantined and reported as a sensor fault.
- MOSFET thermal margin: compute ohmic loss P = Id^2 * Rds(on) and junction temperature Tj = Ta + P * R_theta_JA; keep Tj below 150 C max rating (warn above 125 C).
