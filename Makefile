PYTHON ?= python
ROOT := $(CURDIR)
export PYTHONPATH := $(ROOT)/src

.PHONY: all smoke bubble bubble-widths p1 ck arm-bubble nebula stats stats-full shell-sensitivity clean

# Core analysis that runs from the included processed catalogues.
all: smoke bubble bubble-widths p1 ck arm-bubble nebula stats stats-full shell-sensitivity

smoke:
	$(PYTHON) scripts/run_mc_smoke.py

bubble:
	$(PYTHON) scripts/run_bubble_model.py --pairs-per-bubble 1000 --mode static
	$(PYTHON) scripts/run_bubble_model.py --pairs-per-bubble 1000 --mode expanding
	$(PYTHON) scripts/run_bubble_model.py --pairs-per-bubble 1000 --mode velocity --v-exp 8
	$(PYTHON) scripts/run_bubble_model.py --pairs-per-bubble 1000 --mode feedback --feedback-index 0.6
	$(PYTHON) scripts/run_bubble_model.py --pairs-per-bubble 1000 --mode static --t-young 4
	$(PYTHON) scripts/run_bubble_model.py --pairs-per-bubble 1000 --mode static --age-sampling observed

bubble-widths:
	$(PYTHON) scripts/run_bubble_model.py --pairs-per-bubble 1000 --mode static --shell-width 0.2
	$(PYTHON) scripts/run_bubble_model.py --pairs-per-bubble 1000 --mode static --shell-width 0.4

p1:
	$(PYTHON) scripts/run_p1_validation.py

ck:
	$(PYTHON) scripts/integrate_ck2026.py

arm-bubble:
	$(PYTHON) scripts/run_arm_bubble_model.py

nebula:
	$(PYTHON) scripts/run_rim_nebula_check.py

stats:
	$(PYTHON) scripts/run_spatial_stats.py

stats-full:
	$(PYTHON) scripts/run_spatial_full.py

shell-sensitivity:
	$(PYTHON) scripts/run_shell_sensitivity.py

clean:
	rm -rf results/*.csv results/*.json logs/*.log
