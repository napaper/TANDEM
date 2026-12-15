"""TANDEM (Trucks AND Energy systems, Multi-stage): stepwise planning of truck fleet electrification and depot
energy systems.

The package follows the six stages of the method, one subpackage per stage:

    tandem.prepare    1  raw telematics to trip logs and an hourly year profile per depot
    tandem.analyze    2  how the fleet operates: daily distance, dwell windows, stops away from the depot
    tandem.electrify  3  traction energy of every trip as a battery electric truck (longitudinal dynamics)
    tandem.rank       4  which truck can switch, and which pays off first
    tandem.plan       5  linked stage LPs of the depot energy system and the switching year of every truck
    tandem.scale      6  depot results scaled to national fleets

tandem.reporting writes the run dashboard. REVOL-E-TION, the energy system LP of one stage, is the separate
package ``revoletion``.
"""

__version__ = "6.1.1"

STAGES = ("prepare", "analyze", "electrify", "rank", "plan", "scale")
