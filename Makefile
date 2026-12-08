UV ?= uv
PYTHON := $(UV) run --frozen python
PAPER_DIR := paper
PAPER_NAME := aep_draft
ODI_PAPER_DIR := paper/odi2026
ODI_PAPER_NAME := odi2026_draft
MLFORSYSTEMS_PAPER_DIR := paper/mlforsystems2026
MLFORSYSTEMS_PAPER_NAME := mlforsystems2026_draft
LATEX_FLAGS := -interaction=nonstopmode -halt-on-error -file-line-error
# Main-text page targets. Exceeding one warns and still produces the PDF, so the
# layout can be judged by eye; set STRICT_PAGES=1 to make it a hard failure.
PAGE_LIMIT := 9
ODI_PAGE_LIMIT := 6
MLFORSYSTEMS_PAGE_LIMIT := 4

.PHONY: sync lint test check figures odi-provenance odi-figures odi-poster odi-poster-check odi-page odi-page-check odi-reach-frames mlforsystems-figures paper paper-check paper-clean odi-paper odi-paper-check odi-paper-clean mlforsystems-paper mlforsystems-paper-check mlforsystems-paper-clean vendor-adapter-tests

sync:
	$(UV) sync --frozen --group dev

lint:
	$(UV) run --frozen ruff check .

test:
	$(PYTHON) -m pytest -q

check: lint test

figures:
	$(PYTHON) scripts/build_iclr27_scope_figures.py
	$(PYTHON) scripts/build_iclr_mechanism_forest_figure.py
	$(PYTHON) scripts/build_artifact_task_outcomes_figure.py
	$(PYTHON) scripts/build_cross_policy_replication_figure.py
	$(PYTHON) scripts/build_iclr_fidelity_overview.py
	$(PYTHON) scripts/build_action_timing_paper.py
	$(PYTHON) scripts/report_action_timing_magnitude.py
	$(PYTHON) scripts/report_matched_timing_interpretation.py
	$(PYTHON) scripts/build_iclr_qualification_abstract.py
	$(PYTHON) scripts/report_fresh_policy_prefix_paper.py
	$(PYTHON) scripts/build_compiler_path_figure.py
	$(PYTHON) scripts/build_regime_boundary_figure.py
	$(PYTHON) scripts/build_fresh_policy_fidelity_scatter.py
	$(PYTHON) scripts/convert_svg_figures_to_pdf.py --input-dir paper/figures
	$(PYTHON) scripts/build_iclr_readable_appendix_figures.py
	$(PYTHON) scripts/build_iclr_appendix_layout.py
	$(PYTHON) scripts/report_iclr_fidelity_claim_audit.py

odi-provenance:
	$(PYTHON) scripts/build_odi_headline_provenance.py --check
	$(PYTHON) scripts/report_odi_range_coverage.py --check

odi-figures:
	$(PYTHON) scripts/build_odi_figures.py
	$(PYTHON) scripts/build_odi_qualification_contract_figure.py
	$(PYTHON) scripts/convert_svg_figures_to_pdf.py --input-dir $(ODI_PAPER_DIR)/figures

mlforsystems-figures:
	$(PYTHON) scripts/build_mlforsystems_figures.py
	$(PYTHON) scripts/build_mlforsystems_protocol_flow.py
	$(PYTHON) scripts/convert_svg_figures_to_pdf.py --input-dir $(MLFORSYSTEMS_PAPER_DIR)/figures

paper:
	$(PYTHON) scripts/build_iclr_appendix_layout.py --check
	$(PYTHON) scripts/report_iclr_fidelity_claim_audit.py --check
	cd $(PAPER_DIR) && latexmk -pdf $(LATEX_FLAGS) $(PAPER_NAME).tex
	cd $(PAPER_DIR) && gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite \
		-dCompatibilityLevel=1.5 -dPDFSETTINGS=/prepress \
		-dEmbedAllFonts=true -dSubsetFonts=true \
		-sOutputFile=$(PAPER_NAME).fonts.pdf $(PAPER_NAME).pdf
	mv $(PAPER_DIR)/$(PAPER_NAME).fonts.pdf $(PAPER_DIR)/$(PAPER_NAME).pdf
	$(MAKE) paper-check

paper-check:
	test -s $(PAPER_DIR)/$(PAPER_NAME).pdf
	! grep -Eq "undefined references|Citation .* undefined|Reference .* undefined" \
		$(PAPER_DIR)/$(PAPER_NAME).log
	! grep -Fq "can't use both volume and number" $(PAPER_DIR)/$(PAPER_NAME).blg
	pdffonts $(PAPER_DIR)/$(PAPER_NAME).pdf | \
		awk -f scripts/check_pdffonts.awk
	@set -eu; \
		main_page=$$(sed -n 's/.*newlabel{paper:main-text-end}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' \
			$(PAPER_DIR)/$(PAPER_NAME).aux | tail -n 1); \
		references_page=$$(sed -n 's/.*newlabel{paper:references-start}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' \
			$(PAPER_DIR)/$(PAPER_NAME).aux | tail -n 1); \
		test -n "$$main_page"; \
		test -n "$$references_page"; \
		printf 'main_text_end_page=%s\n' "$$main_page"; \
		printf 'references_start_page=%s\n' "$$references_page"; \
		if [ "$$main_page" -gt $(PAGE_LIMIT) ]; then \
			printf 'WARNING: main text ends on page %s, target is %s. Inspect the PDF and trim before submission.\n' \
				"$$main_page" '$(PAGE_LIMIT)' >&2; \
			if [ -n "$${STRICT_PAGES:-}" ]; then exit 1; fi; \
		fi
	@printf 'build_commit=%s\n' "$$(git -c safe.directory="$$(pwd)" rev-parse HEAD)"
	@sha256sum $(PAPER_DIR)/$(PAPER_NAME).pdf

.PHONY: iclr-auxiliary-paper
iclr-auxiliary-paper:
	$(PYTHON) scripts/build_iclr_readable_tables.py --check
	cd $(PAPER_DIR) && latexmk -pdf $(LATEX_FLAGS) iclr_auxiliary_controls.tex
	cd $(PAPER_DIR) && gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite \
		-dCompatibilityLevel=1.5 -dPDFSETTINGS=/prepress \
		-dEmbedAllFonts=true -dSubsetFonts=true \
		-sOutputFile=iclr_auxiliary_controls.fonts.pdf iclr_auxiliary_controls.pdf
	mv $(PAPER_DIR)/iclr_auxiliary_controls.fonts.pdf $(PAPER_DIR)/iclr_auxiliary_controls.pdf
	! grep -Eq "undefined references|Citation .* undefined|Reference .* undefined" \
		$(PAPER_DIR)/iclr_auxiliary_controls.log
	pdffonts $(PAPER_DIR)/iclr_auxiliary_controls.pdf | awk -f scripts/check_pdffonts.awk

paper-clean:
	cd $(PAPER_DIR) && latexmk -C $(PAPER_NAME).tex
	rm -f $(PAPER_DIR)/$(PAPER_NAME).fonts.pdf

odi-poster:
	$(PYTHON) scripts/build_odi_poster.py --pdf

odi-poster-check:
	$(PYTHON) scripts/build_odi_poster.py --check

odi-page:
	$(PYTHON) scripts/build_odi_project_page.py

odi-page-check:
	$(PYTHON) scripts/build_odi_project_page.py --check

odi-reach-frames:
	MUJOCO_GL=egl .venv_mujoco/bin/python scripts/build_odi_reach_frames.py

odi-paper: odi-provenance
	cd $(ODI_PAPER_DIR) && latexmk -pdf $(LATEX_FLAGS) $(ODI_PAPER_NAME).tex
	cd $(ODI_PAPER_DIR) && gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite \
		-dCompatibilityLevel=1.5 -dPDFSETTINGS=/prepress \
		-dEmbedAllFonts=true -dSubsetFonts=true \
		-sOutputFile=$(ODI_PAPER_NAME).fonts.pdf $(ODI_PAPER_NAME).pdf
	mv $(ODI_PAPER_DIR)/$(ODI_PAPER_NAME).fonts.pdf \
		$(ODI_PAPER_DIR)/$(ODI_PAPER_NAME).pdf
	$(MAKE) odi-paper-check

odi-paper-check:
	test -s $(ODI_PAPER_DIR)/$(ODI_PAPER_NAME).pdf
	! grep -Eq "undefined references|Citation .* undefined|Reference .* undefined" \
		$(ODI_PAPER_DIR)/$(ODI_PAPER_NAME).log
	@set -eu; \
		main_page=$$(sed -n 's/.*newlabel{odi:main-text-end}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' \
			$(ODI_PAPER_DIR)/$(ODI_PAPER_NAME).aux | tail -n 1); \
		references_page=$$(sed -n 's/.*newlabel{odi:references-start}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' \
			$(ODI_PAPER_DIR)/$(ODI_PAPER_NAME).aux | tail -n 1); \
		appendix_page=$$(sed -n 's/.*newlabel{odi:appendix-start}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' \
			$(ODI_PAPER_DIR)/$(ODI_PAPER_NAME).aux | tail -n 1); \
		test -n "$$main_page"; \
		test -n "$$references_page"; \
		test -n "$$appendix_page"; \
		test "$$appendix_page" -gt "$$references_page"; \
		printf 'odi_main_text_end_page=%s\n' "$$main_page"; \
		printf 'odi_references_start_page=%s\n' "$$references_page"; \
		printf 'odi_appendix_start_page=%s\n' "$$appendix_page"; \
		if [ "$$main_page" -gt $(ODI_PAGE_LIMIT) ]; then \
			printf 'WARNING: ODI main text ends on page %s, target is %s.\n' \
				"$$main_page" '$(ODI_PAGE_LIMIT)' >&2; \
			if [ -n "$${STRICT_PAGES:-}" ]; then exit 1; fi; \
		fi
	pdffonts $(ODI_PAPER_DIR)/$(ODI_PAPER_NAME).pdf | \
		awk -f scripts/check_pdffonts.awk
	@set -eu; \
		pdf_text=$$(mktemp); \
		trap 'rm -f "$$pdf_text"' EXIT; \
		pdftotext -enc UTF-8 -raw \
			$(ODI_PAPER_DIR)/$(ODI_PAPER_NAME).pdf "$$pdf_text"; \
		grep -Fq 'chanseok.kang@lge.com' "$$pdf_text"; \
		tr '\n' ' ' < "$$pdf_text" | grep -Fq 'NeurIPS 2026 Workshop on On-Device Intelligence: Foundation Models under Real-World Constraints.'; \
		if grep -Fq 'Conference on Neural Information Processing Systems' "$$pdf_text"; then exit 1; fi; \
		grep -Fq 'hailo8' "$$pdf_text"; \
		grep -Fq 'observation' "$$pdf_text"; \
		grep -Fq 'HailoRT 4.20.0' "$$pdf_text"
	@sha256sum $(ODI_PAPER_DIR)/$(ODI_PAPER_NAME).pdf
odi-paper-clean:
	cd $(ODI_PAPER_DIR) && latexmk -C $(ODI_PAPER_NAME).tex
	rm -f $(ODI_PAPER_DIR)/$(ODI_PAPER_NAME).fonts.pdf

mlforsystems-paper:
	cd $(MLFORSYSTEMS_PAPER_DIR) && latexmk -pdf $(LATEX_FLAGS) $(MLFORSYSTEMS_PAPER_NAME).tex
	cd $(MLFORSYSTEMS_PAPER_DIR) && gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite \
		-dCompatibilityLevel=1.5 -dPDFSETTINGS=/prepress \
		-dEmbedAllFonts=true -dSubsetFonts=true \
		-sOutputFile=$(MLFORSYSTEMS_PAPER_NAME).fonts.pdf $(MLFORSYSTEMS_PAPER_NAME).pdf
	mv $(MLFORSYSTEMS_PAPER_DIR)/$(MLFORSYSTEMS_PAPER_NAME).fonts.pdf \
		$(MLFORSYSTEMS_PAPER_DIR)/$(MLFORSYSTEMS_PAPER_NAME).pdf
	$(MAKE) mlforsystems-paper-check

mlforsystems-paper-check:
	test -s $(MLFORSYSTEMS_PAPER_DIR)/$(MLFORSYSTEMS_PAPER_NAME).pdf
	! grep -Eq "undefined references|Citation .* undefined|Reference .* undefined" \
		$(MLFORSYSTEMS_PAPER_DIR)/$(MLFORSYSTEMS_PAPER_NAME).log
	@set -eu; \
		main_page=$$(sed -n 's/.*newlabel{mlforsystems:main-text-end}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' \
			$(MLFORSYSTEMS_PAPER_DIR)/$(MLFORSYSTEMS_PAPER_NAME).aux | tail -n 1); \
		test -n "$$main_page"; \
		printf 'mlforsystems_main_text_end_page=%s\n' "$$main_page"; \
		if [ "$$main_page" -gt $(MLFORSYSTEMS_PAGE_LIMIT) ]; then \
			printf 'WARNING: ML for Systems main text ends on page %s, target is %s.\n' \
				"$$main_page" '$(MLFORSYSTEMS_PAGE_LIMIT)' >&2; \
			if [ -n "$${STRICT_PAGES:-}" ]; then exit 1; fi; \
		fi
	pdffonts $(MLFORSYSTEMS_PAPER_DIR)/$(MLFORSYSTEMS_PAPER_NAME).pdf | \
		awk -f scripts/check_pdffonts.awk
	@set -eu; \
		pdf_text=$$(mktemp); \
		trap 'rm -f "$$pdf_text"' EXIT; \
		pdftotext -enc UTF-8 -raw \
			$(MLFORSYSTEMS_PAPER_DIR)/$(MLFORSYSTEMS_PAPER_NAME).pdf "$$pdf_text"; \
		grep -Fq 'email' "$$pdf_text"; \
		grep -Fq 'compiler manifests' "$$pdf_text"; \
		grep -Fq 'hailo8' "$$pdf_text"
	@sha256sum $(MLFORSYSTEMS_PAPER_DIR)/$(MLFORSYSTEMS_PAPER_NAME).pdf

mlforsystems-paper-clean:
	cd $(MLFORSYSTEMS_PAPER_DIR) && latexmk -C $(MLFORSYSTEMS_PAPER_NAME).tex
	rm -f $(MLFORSYSTEMS_PAPER_DIR)/$(MLFORSYSTEMS_PAPER_NAME).fonts.pdf \
		$(MLFORSYSTEMS_PAPER_DIR)/$(MLFORSYSTEMS_PAPER_NAME).bbl

MLSYS_PAPER_DIR := paper/mlsys2026
MLSYS_PAPER_NAME := mlsys2026_draft
MLSYS_PAGE_LIMIT := 10
DETECTION_PYTHON ?= .venv_detection/bin/python

mlsys-figures:
	$(PYTHON) scripts/report_corpus_a_content.py
	$(PYTHON) scripts/report_corpus_b_content.py
	$(PYTHON) scripts/report_corpus_b_full_content.py
	$(PYTHON) scripts/report_corpus_c_criteria.py
	$(PYTHON) scripts/report_corpus_c_association.py
	$(PYTHON) scripts/report_mlsys_corpus_c.py
	$(PYTHON) scripts/report_mlsys_corpus_c_summary.py
	$(PYTHON) scripts/report_corpus_c_inventory.py
	$(PYTHON) scripts/report_mlsys_contract_evidence.py
	$(PYTHON) scripts/report_mlsys_invalidation.py
	$(PYTHON) scripts/report_mlsys_runtime_context.py
	$(PYTHON) scripts/report_mlsys_architecture_paper.py
	$(PYTHON) scripts/report_mlsys_frozen_record_paper.py
	$(PYTHON) scripts/report_mlsys_resnet_device_paper.py
	$(PYTHON) scripts/report_mlsys_rebuild_paper.py
	$(PYTHON) scripts/report_mlsys_hashseed_paper.py
	$(PYTHON) scripts/report_mlsys_qairt_audit.py
	$(PYTHON) scripts/report_mlsys_qairt_control.py
	$(PYTHON) scripts/report_mlsys_qairt_replication.py
	$(PYTHON) scripts/report_mlsys_qairt_sweep.py
	$(PYTHON) scripts/report_mlsys_seed_factorial.py
	$(PYTHON) scripts/report_mlsys_worked_example.py
	$(PYTHON) scripts/report_mlsys_workflow_build_paper.py
	$(PYTHON) scripts/report_mlsys_qairt_fresh_inputs_paper.py
	$(PYTHON) scripts/report_mlsys_workflow_cost_paper.py
	$(PYTHON) scripts/report_mlsys_followup_replay_scope.py
	$(PYTHON) scripts/report_mlsys_openvino_sweep.py
	$(PYTHON) scripts/report_mlsys_tensorrt_rebuild.py
	$(PYTHON) scripts/report_mlsys_llm_calibrator_sweep.py
	$(PYTHON) scripts/report_mlsys_gptq_layer0.py
	$(PYTHON) scripts/report_mlsys_turboquant_paper.py
	$(PYTHON) scripts/report_mlsys_fingerprint_share.py
	$(PYTHON) scripts/report_mlsys_static_share.py
	$(PYTHON) scripts/report_mlsys_sdk_recovery_paper.py
	$(PYTHON) scripts/report_mlsys_calibrator_summary.py
	$(PYTHON) scripts/report_mlsys_hashseed_value.py
	$(DETECTION_PYTHON) -B scripts/report_mlsys_detection_task_results.py
	$(DETECTION_PYTHON) -B scripts/report_mlsys_detection_live_reuse.py
	$(DETECTION_PYTHON) -B scripts/report_detector_cross_cpu.py
	$(PYTHON) scripts/build_mlsys_discriminability_figure.py
	$(PYTHON) scripts/build_mlsys_discriminability_figure.py --axes keys
	$(PYTHON) scripts/report_mlsys_new_model_reuse.py
	$(PYTHON) scripts/report_mlsys_reuse_synthesis.py
	$(PYTHON) scripts/report_mlsys_cost_breakdown.py
	$(PYTHON) scripts/report_mlsys_bytes_cost_paper.py
	$(PYTHON) scripts/report_mlsys_bytes_lean.py
	$(PYTHON) scripts/report_mlsys_lock_index.py
	$(PYTHON) scripts/report_mlsys_corpus_a_combined.py
	$(PYTHON) scripts/report_mlsys_decision_appendix.py
	$(PYTHON) scripts/report_mlsys_stale_decision_impact.py
	$(PYTHON) scripts/report_mlsys_lean_device_host.py
	$(PYTHON) scripts/report_mlsys_panel_transfer.py
	$(PYTHON) scripts/report_mlsys_qairt_key_audit.py
	$(PYTHON) scripts/report_mlsys_qairt_key_prospective.py
	$(PYTHON) scripts/report_mlsys_device_host_split.py
	$(PYTHON) scripts/build_mlsys_device_host_figure.py
	$(PYTHON) scripts/build_mlsys_amortization_figure.py
	$(PYTHON) scripts/report_mlsys_hailo_driver_note.py
	$(PYTHON) scripts/build_mlsys_reuse_cost_figure.py
	$(PYTHON) scripts/report_mlsys_core_replay.py
	$(PYTHON) scripts/report_mlsys_review_package.py
	$(PYTHON) scripts/convert_svg_figures_to_pdf.py --input-dir $(MLSYS_PAPER_DIR)/figures --embed-fonts

mlsys-paper: mlsys-figures
	cd $(MLSYS_PAPER_DIR) && latexmk -pdf $(LATEX_FLAGS) $(MLSYS_PAPER_NAME).tex
	$(MAKE) mlsys-paper-check

mlsys-paper-check:
	test -s $(MLSYS_PAPER_DIR)/$(MLSYS_PAPER_NAME).pdf
	$(PYTHON) scripts/check_mlsys_submission.py --combined
	@set -eu; \
		main_page=$$(sed -n 's/.*newlabel{mlsys:main-text-end}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' \
			$(MLSYS_PAPER_DIR)/$(MLSYS_PAPER_NAME).aux | tail -n 1); \
		test -n "$$main_page"; \
		printf 'mlsys_main_text_end_page=%s\n' "$$main_page"; \
		if [ "$$main_page" -gt $(MLSYS_PAGE_LIMIT) ]; then \
			printf 'WARNING: MLSys main text ends on page %s, target is %s.\n' \
				"$$main_page" '$(MLSYS_PAGE_LIMIT)' >&2; \
			if [ -n "$${STRICT_PAGES:-}" ]; then exit 1; fi; \
		fi

mlsys-paper-clean:
	cd $(MLSYS_PAPER_DIR) && latexmk -C $(MLSYS_PAPER_NAME).tex

# Single-focus candidate beside the submission draft; same fragments and appendix.
.PHONY: mlsys-candidate
mlsys-candidate: mlsys-figures
	cd $(MLSYS_PAPER_DIR) && latexmk -pdf $(LATEX_FLAGS) candidate_reuse_keys.tex
	@set -eu; \
		log=$(MLSYS_PAPER_DIR)/candidate_reuse_keys.log; \
		! grep -E "Overfull|Float too large|undefined" $$log; \
		main_page=$$(sed -n 's/.*newlabel{mlsys:main-text-end}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' \
			$(MLSYS_PAPER_DIR)/candidate_reuse_keys.aux | tail -n 1); \
		test -n "$$main_page" && test "$$main_page" -le 10; \
		echo "Candidate main text ends on page $$main_page."
	$(MAKE) mlsys-submission-check

.PHONY: mlsys-submission mlsys-submission-check
mlsys-submission: mlsys-figures
	cd $(MLSYS_PAPER_DIR) && latexmk -pdf $(LATEX_FLAGS) mlsys2027_main.tex
	cd $(MLSYS_PAPER_DIR) && latexmk -pdf $(LATEX_FLAGS) mlsys2027_supplement.tex
	cd $(MLSYS_PAPER_DIR) && latexmk -pdf $(LATEX_FLAGS) mlsys2027_main.tex
	cd $(MLSYS_PAPER_DIR) && latexmk -pdf $(LATEX_FLAGS) mlsys2027_supplement.tex
	$(PYTHON) scripts/mlsys_release_manifest.py
	$(MAKE) mlsys-submission-check

mlsys-submission-check:
	$(PYTHON) scripts/report_corpus_a_content.py --check
	$(PYTHON) scripts/report_corpus_b_content.py --check
	$(PYTHON) scripts/report_corpus_b_full_content.py --check
	$(PYTHON) scripts/report_corpus_c_criteria.py --check
	$(PYTHON) scripts/report_corpus_c_association.py --check
	$(PYTHON) scripts/report_mlsys_corpus_c.py --check
	$(PYTHON) scripts/report_mlsys_corpus_c_summary.py --check
	$(PYTHON) scripts/report_corpus_c_inventory.py --check
	$(PYTHON) scripts/report_mlsys_contract_evidence.py --check
	$(PYTHON) scripts/report_mlsys_invalidation.py --check
	$(PYTHON) scripts/report_mlsys_runtime_context.py --check
	$(PYTHON) scripts/report_mlsys_architecture_paper.py --check
	$(PYTHON) scripts/report_mlsys_frozen_record_paper.py --check
	$(PYTHON) scripts/report_mlsys_resnet_device_paper.py --check
	$(PYTHON) scripts/report_mlsys_rebuild_paper.py --check
	$(PYTHON) scripts/report_mlsys_hashseed_paper.py --check
	$(PYTHON) scripts/report_mlsys_qairt_audit.py --check
	$(PYTHON) scripts/report_mlsys_qairt_control.py --check
	$(PYTHON) scripts/check_mlsys_qairt_sweep_output_repeats.py --check
	$(PYTHON) scripts/report_mlsys_qairt_replication.py --check
	$(PYTHON) scripts/report_mlsys_qairt_sweep.py --check
	$(PYTHON) scripts/report_mlsys_seed_factorial.py --check
	$(PYTHON) scripts/report_mlsys_seed_factorial_main.py --check
	$(PYTHON) scripts/report_mlsys_worked_example.py --check
	$(PYTHON) scripts/report_mlsys_workflow_build_paper.py --check
	$(PYTHON) scripts/report_mlsys_qairt_fresh_inputs_paper.py --check
	$(PYTHON) scripts/report_mlsys_workflow_cost_paper.py --check
	$(PYTHON) scripts/report_mlsys_followup_replay_scope.py --check
	$(PYTHON) scripts/report_mlsys_openvino_sweep.py --check
	$(PYTHON) scripts/report_mlsys_tensorrt_rebuild.py --check
	$(PYTHON) scripts/analyze_mlsys_llm_calibrator_sweep.py --check
	$(PYTHON) scripts/report_mlsys_llm_calibrator_sweep.py --check
	$(PYTHON) scripts/report_mlsys_gptq_layer0.py --check
	$(PYTHON) scripts/report_mlsys_turboquant_paper.py --check
	$(PYTHON) scripts/report_mlsys_fingerprint_share.py --check
	$(PYTHON) scripts/report_mlsys_static_share.py --check
	$(PYTHON) scripts/report_mlsys_discrimination.py --check
	$(PYTHON) scripts/report_mlsys_discrimination_paper.py --check
	$(PYTHON) scripts/analyze_mlsys_static_attribution.py --check
	$(PYTHON) scripts/report_mlsys_static_attribution.py --check
	$(PYTHON) scripts/analyze_mlsys_static_cost_floor.py --check
	$(PYTHON) scripts/report_mlsys_static_cost_floor.py --check
	$(PYTHON) scripts/report_mlsys_static_amortization.py --check
	$(PYTHON) scripts/report_mlsys_new_model_reuse.py --check
	$(PYTHON) scripts/report_mlsys_reuse_synthesis.py --check
	$(PYTHON) scripts/analyze_mlsys_cost_breakdown.py --check
	$(PYTHON) scripts/report_mlsys_cost_breakdown.py --check
	$(PYTHON) scripts/report_mlsys_bytes_cost_paper.py --check
	$(PYTHON) scripts/report_mlsys_bytes_lean.py --check
	$(PYTHON) scripts/report_mlsys_lock_index.py --check
	$(PYTHON) scripts/report_mlsys_corpus_a_combined.py --check
	$(PYTHON) scripts/report_mlsys_decision_appendix.py --check
	$(PYTHON) scripts/report_mlsys_stale_decision_impact.py --check
	$(PYTHON) scripts/report_mlsys_lean_device_host.py --check
	$(PYTHON) scripts/report_mlsys_panel_transfer.py --check
	$(PYTHON) scripts/report_mlsys_qairt_key_audit.py --check
	$(PYTHON) scripts/report_mlsys_qairt_key_prospective.py --check
	$(PYTHON) scripts/report_mlsys_device_host_split.py --check
	$(PYTHON) scripts/build_mlsys_device_host_figure.py --check
	$(PYTHON) scripts/build_mlsys_amortization_figure.py --check
	$(PYTHON) scripts/observe_hailo_driver_warnings.py --check
	$(PYTHON) scripts/report_mlsys_hailo_driver_note.py --check
	$(PYTHON) scripts/build_mlsys_reuse_cost_figure.py --check
	$(PYTHON) scripts/report_mlsys_core_replay.py --check
	$(PYTHON) scripts/report_mlsys_review_package.py --check
	$(PYTHON) scripts/report_mlsys_hailo_version_transfer.py --check
	$(PYTHON) scripts/report_mlsys_sdk_recovery_paper.py --check
	$(PYTHON) scripts/verify_mlsys_fingerprint_share.py --check
	$(PYTHON) scripts/report_mlsys_calibrator_summary.py --check
	$(PYTHON) scripts/report_mlsys_decision_impact.py --check
	$(PYTHON) scripts/report_mlsys_cache_key_baselines.py --check
	$(PYTHON) scripts/report_mlsys_tensorrt_sweep.py --check
	$(PYTHON) scripts/report_mlsys_record_cost.py --check
	$(PYTHON) scripts/report_mlsys_history_replay.py --check
	$(PYTHON) scripts/report_mlsys_hashseed_value.py --check
	$(DETECTION_PYTHON) -B scripts/report_mlsys_detection_task_results.py --check
	$(DETECTION_PYTHON) -B scripts/report_mlsys_detection_live_reuse.py --check
	$(DETECTION_PYTHON) -B scripts/report_detector_cross_cpu.py --check
	$(PYTHON) scripts/check_mlsys_submission.py --page-limit $(MLSYS_PAGE_LIMIT)
	$(PYTHON) scripts/mlsys_release_manifest.py --check

vendor-adapter-tests:
	$(PYTHON) -m pytest -q \
		tests/test_gate0_tensorrt_runner.py \
		tests/test_gate0_openvino_runner.py
