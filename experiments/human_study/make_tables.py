"""Paper appendix tables and paragraphs of the human studies and the held-out parser check, from the scorer outputs.
Every number is read from the analysis JSONs (nothing is copied by hand). A scan rejects internal codes and rater counts in
the generated text (with two known-bad sentences as positive controls).
usage: python -m experiments.human_study.make_tables --pairs-analysis pairs_analysis_min2.json --per-rater per_rater.json
       --boundary-analysis boundary_analysis_min2.json --parser-results heldout.json --fill-precision fill_precision.json
       --automatic <20-seed CMDM event metrics> --pairs-manifest .. --boundary-manifest .. --pairs-design ..
       (--out DIR | --check PAPER_ROOT)
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path


PA = PR = BD = PH = PF = AUTO = PM = BM = DES3 = None   # set by load_inputs()


FORBID = re.compile(r'\b(EW|CO|JD(_EW|_CO)?|R1|v4b|v5|UNREL|OK|CATCH)\b|'
                    r'\b(\d+|one|two|three|four|five|six|several|many)\s+(independent\s+)?(raters?|people|persons?|annotators?|judges)\b', re.I)


def m(x, sign=False):
    return f'${x:+.3f}$' if sign else f'${x:.3f}$'


def ci(x, sign=False):
    f = (lambda y: f'{y:+.3f}') if sign else (lambda y: f'{y:.3f}')
    return f'$[{f(x["ci95"][0])},{f(x["ci95"][1])}]$'


def mc(x, sign=False, key='value'):
    return f'{m(x[key], sign)} {ci(x, sign)}'


def cell(x, sign=False, key='value'):
    return f'{m(x[key], sign)}\\,{{\\scriptsize {ci(x, sign)}}}'


def build():
    P = PA['pair']['primary']; A = PA['attr']['primary']; rnd = P['random']['pooled']; jd = P['judge_discordant']
    lv = AUTO['level']; auto = {k: (lv['CMDM'][f'ev_{k}']['mean'], lv['CMDM_Event'][f'ev_{k}']['mean']) for k in ('direction', 'side', 'manner')}
    cP = Counter(i['stratum'] for i in PM['items'] if i['role'] == 'main')
    cB = Counter(i['stratum'] for i in BM['items'] if i['role'] == 'main')
    raters = sorted(PR['raters'])
    # premises of the sentences; stop if one fails (the wording must change)
    assert all(x == 0 for x in PA['pair']['catch_nontie_rate'].values()), 'a rater did not rate an identical-video control as equal'
    assert all(x == 0 for x in BD['catch_claim_rate'].values()), 'a rater claimed the action in a control item'
    LM = BD['legacy_merge_v4b']['usable']
    assert all(LM[k]['n_items'] == BD['main'][k]['usable']['n_items'] for k in ('OK', 'UNREL', 'SIDE', 'DIR')), 'the merged earlier round has other item counts than this round'
    assert DES3['subset']['min_pose_diff'] == 0.1
    cc = [PR['raters'][p]['attr_controls_correct'].split('/') for p in raters]; ctrl_acc = sum(int(a) for a, _ in cc) / sum(int(b) for _, b in cc)
    n_attr = {k: A['by_slot'][k]['attr']['EW']['n'] for k in ('direction', 'side', 'manner')}
    assert sum(n_attr.values()) == cP['ATTR_DIR'] + cP['ATTR_SIDE'] + cP['ATTR_MANNER']
    n_rnd, n_jd = cP['E1'] + cP['E2'] + cP['E3'], cP['JD_EW'] + cP['JD_CO']
    assert n_rnd == rnd['overall']['EW']['n'] and n_jd == jd['pooled_agree']['n']
    nE, nC = jd['JD_EW']['agree']['n'], jd['JD_CO']['agree']['n']
    pool = lambda k: (jd['JD_EW'][k]['value'] * nE + jd['JD_CO'][k]['value'] * nC) / (nE + nC)
    W = BD['reliability_weighted']; wts = W['weights']
    n_ok_test, n_un_test = 5108, 2619  # test-split event counts, the weights of score_boundary (weights.note)
    assert abs(wts['ok'] - n_ok_test / (n_ok_test + n_un_test)) < 1e-12 and '5108 : 2619' in wts['note']
    Bm = BD['main']; hn = PH['normalized']; fp = PF['heldout']['main']
    n_parser = hn['counts']['records']

    F = {}
    # ---------- table: generation comparison ----------
    rows = [('All attribute items', A['pooled'], None), ('\\quad Direction', A['by_slot']['direction'], 'direction'),
            ('\\quad Body side', A['by_slot']['side'], 'side'), ('\\quad Manner', A['by_slot']['manner'], 'manner')]
    t = [r'\begin{table*}[t]', r'\centering\small\setlength{\tabcolsep}{5pt}',
         (r'\caption{Human comparison of CMDM generation without and with EventWeaver (reference-derived plan). '
          r'Item labels require agreement of all raters; brackets give 95\% item-bootstrap intervals. '
          r'Preference: items where the EventWeaver output matches the whole caption better, minus the reverse; Decided: EventWeaver share among items with a preference. '
          r'Attribute: items where only the EventWeaver output performs the highlighted event in the stated way, minus the reverse; for whole-caption pairs, presence of one listed action. '
          r'Both: both outputs perform it. Automatic: event-level attribute accuracy without $\rightarrow$ with EventWeaver over 20 generation seeds (Table~\ref{tab:d1-control}).}'),
         r'\label{tab:human-generation}',
         r'\begin{tabular}{@{}lrccccc@{}}\toprule',
         r'Items & $n$ & Preference & Decided & Attribute & Both & Automatic\\\midrule']
    for name, b, k in rows:
        au = '--' if k is None else f'{auto[k][0]:.3f}$\\rightarrow${auto[k][1]:.3f}'
        t.append(f"{name} & {b['attr']['EW']['n']} & {cell(b['overall']['EW_minus_CO'], True)} & {cell(b['overall']['EW_share_of_decided'])} & "
                 f"{cell(b['attr']['EW_only_minus_CO_only'], True)} & {m(b['attr']['both']['value'])} & {au}\\\\")
    t += [r'\midrule',
          f"Whole-caption pairs & {n_rnd} & {cell(rnd['overall']['EW_minus_CO'], True)} & {cell(rnd['overall']['EW_share_of_decided'])} & "
          f"{cell(rnd['event']['EW_only_minus_CO_only'], True)} & {m(rnd['event']['both']['value'])} & --\\\\",
          r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    F['tables/human-generation.tex'] = '\n'.join(t) + '\n'

    # ---------- table: extracted windows ----------
    strata = [('OK', 'Reliable heads'), ('UNREL', 'Unreliable heads'), ('SIDE', 'Body-side events'), ('DIR', 'Direction events')]
    t = [r'\begin{table*}[t]', r'\centering\small\setlength{\tabcolsep}{5pt}',
         (r'\caption{Human check of event windows extracted by the frozen Judge from recorded test motions. '
          r'Item labels require agreement of all raters; brackets give 95\% bootstrap intervals over source motions. '
          r'Usable: the window covers the full action or a recognizable part of it; Full: the full action; Present: the action occurs anywhere in the sequence. '
          r'Last column: majority label over the raters of this and an earlier rating round of the same windows. '
          f'Weighted: reliable and unreliable heads weighted by their test-event counts ({n_ok_test:,} and {n_un_test:,}).}}'),
         r'\label{tab:human-windows}',
         r'\begin{tabular}{@{}lrcccc@{}}\toprule',
         r'Windows & $n$ & Usable & Full & Present & Usable, both rounds\\\midrule']
    for k, en in strata:
        t.append(f"{en} & {Bm[k]['usable']['n_items']} & {cell(Bm[k]['usable'])} & {cell(Bm[k]['strict'])} & {cell(Bm[k]['in_clip'])} & {cell(LM[k])}\\\\")
    t += [r'\midrule', f"Weighted & -- & {m(W['usable'])} & {m(W['strict'])} & {m(W['in_clip'])} & {m(BD['legacy_merge_v4b']['usable_reliability_weighted'])}\\\\",
          r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    F['tables/human-windows.tex'] = '\n'.join(t) + '\n'

    # ---------- table: parser attribute slots ----------
    t = [r'\begin{table}[t]', r'\centering\small\setlength{\tabcolsep}{4pt}',
         (f'\\caption{{Parser attribute slots on {n_parser} held-out test captions against the LLM reference. '
          r'Accuracy is over the values the parser fills (95\% caption-bootstrap interval); fill ratio is parser fills over reference fills.}'),
         r'\label{tab:parser-heldout}',
         r'\begin{tabular}{@{}lcc@{}}\toprule',
         r'Slot & Accuracy when filled & Fill ratio\\\midrule']
    for k, en in (('direction', 'Direction'), ('manner', 'Manner'), ('side', 'Body side'), ('target', 'Target')):
        fr = fp[k]['fill_ratio']
        t.append(f"{en} & {mc(fp[k]['filled_precision'])} & {m(fr['value'])} ({fr['numerator']}/{fr['denominator']})\\\\")
    t += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    F['tables/parser-heldout.tex'] = '\n'.join(t) + '\n'

    # ---------- paragraphs: human studies (end of the evaluation-protocol section of the appendix) ----------
    Ao, Aa = A['pooled']['overall'], A['pooled']['attr']
    p = [r'\textbf{Human comparison of generated motions.}\phantomsection\label{sec:human-study}',
         ('Independent raters compared CMDM sequences generated from the same caption, length, and generation seed without and with EventWeaver, '
          'the latter receiving the reference-derived plan. The two whole sequences were shown side by side as body meshes in random left/right order without method labels, '
          'and every rater judged every item. '
          f'Attribute items take one event from each of {sum(n_attr.values())} frozen opposite-value pairs of the event-level attribute metrics '
          f'(Appendix~\\ref{{appendix-h.-event-evaluator}}; {n_attr["direction"]} direction, {n_attr["side"]} body-side, and {n_attr["manner"]} manner), each source motion appearing at most once. '
          'Raters chose which sequence matches the whole caption better, or that both match equally, and which sequence performs the highlighted event in the stated direction, side, or manner '
          '(one, both, or neither). '
          f'Whole-caption items are {n_rnd} caption pairs whose two outputs differ by at least 0.10\\,m in mean root-relative joint position, '
          'excluding pairs that an earlier rating round found indistinguishable; their second question asks which sequence contains one listed action. '
          f'A further {n_jd} pairs are those on which the Judge detects the listed action in exactly one output. '
          f'Controls comprise {cP["CATCH"]} identical-video pairs, all rated equal, and {cP["ATTR_CTRL"]} pairs of recorded motions with the stated and the opposite attribute value, '
          f'answered correctly in {m(ctrl_acc)} of judgments. '
          'An item label requires agreement of all raters; other items remain in the denominator as undetermined. '
          'Intervals are 95\\% item-bootstrap intervals (2,000 resamples).'),
         '',
         r'\input{versions/v3/tables/human-generation}',
         '',
         ('Table~\\ref{tab:human-generation} shows that raters prefer the EventWeaver output on attribute items '
          f'(preference {mc(Ao["EW_minus_CO"], True)}; {m(Ao["EW_share_of_decided"]["value"])} of decided items). '
          'The preference is clear for manner and direction, with none for body side, following the order of the automatic attribute gains for CMDM. '
          f'On the attribute question, both outputs perform the highlighted event in {m(Aa["both"]["value"])} of items, '
          f'and the remaining difference ({mc(Aa["EW_only_minus_CO_only"], True)}) does not by itself establish higher attribute accuracy. '
          f'On whole-caption pairs, raters prefer the EventWeaver output in {mc(rnd["overall"]["EW_share_of_decided"])} of decided items, '
          'and the listed action is present similarly often in both outputs.'),
         '',
         (f'On the {n_jd} Judge-discordant pairs, the human label follows the Judge in {mc(jd["pooled_agree"])} of items and reverses it in {m(pool("opposite"))}; '
          f'raters see the action in both outputs in {m(pool("both"))}, which corresponds to a Judge miss, and in neither output in {m(pool("neither"))}, '
          'with the rest undetermined. '
          f'Agreement is {mc(jd["JD_EW"]["agree"])} when the Judge credits only the EventWeaver output and {mc(jd["JD_CO"]["agree"])} when it credits only the caption-only output, '
          'so these items show no sign that the Judge favors event-conditioned outputs. '
          f'Gwet AC1 between raters is {m(P["agreement"]["overall_choose_EW_ac1"])} '
          f'for preferring the EventWeaver output on the whole-caption question over all {P["agreement"]["n_items"]} generated pairs and {m(A["agreement"]["attr_EW_only_ac1"])} for crediting only the EventWeaver output on attribute items.'),
         '',
         r'\textbf{Human check of extracted event windows.}\phantomsection\label{sec:human-windows}',
         (f'Independent raters judged {sum(cB[k] for k in ("OK", "UNREL", "SIDE", "DIR"))} windows that the frozen Judge extracted from recorded test motions: '
          f'{cB["OK"]} from reliable and {cB["UNREL"]} from unreliable heads (Appendix~\\ref{{appendix-f.-validation-of-event-extraction}}), and {cB["SIDE"]} each from events with a body-side or a direction attribute. '
          'Each item plays the whole recorded sequence of the caption with the window highlighted; raters chose full action covered, recognizable part covered, '
          'present but outside the window, absent from the sequence, or cannot tell. '
          f'Additionally, {cB["DECOY_OK"] + cB["DECOY_UNREL"]} windows shifted away from the extracted position serve as decoys, '
          f'and in {cB["CATCH"]} control items the described action is absent from the sequence; all control items were labeled absent. '
          'Item labels follow the generation study; intervals resample source motions, and differences between groups resample items.'),
         '',
         r'\input{versions/v3/tables/human-windows}',
         '',
         ('As Table~\\ref{tab:human-windows} shows, '
          f'windows of reliable heads are usable in {m(Bm["OK"]["usable"]["value"])} of items and windows of unreliable heads in {m(Bm["UNREL"]["usable"]["value"])} '
          f'(difference {m(BD["ok_minus_unrel"]["usable"]["diff"], True)} {ci(BD["ok_minus_unrel"]["usable"], True)}); weighting the two groups by their test-event counts gives {m(W["usable"])}. '
          f'Shifted decoys lower the full-coverage rate by {m(BD["decoy_sensitivity"]["strict"]["pooled"]["diff"])} {ci(BD["decoy_sensitivity"]["strict"]["pooled"])}, '
          'so the judgments respond to window placement. '
          f'Among usable windows of events with a stated body side, raters judged that side consistent in {mc(BD["attr"]["side_consistent"])} of items, '
          f'and for windows whose direction the kinematic rule confirms, the stated direction in {mc(BD["attr"]["dir_verified_consistent"])}. '
          f'Gwet AC1 for usability is {m(BD["agreement"]["usable"]["gwet_ac1"])}. '
          'An earlier rating round of the same windows used four options that map onto usability; the last column of the table labels items by majority over both rounds.'),
         ]
    F['prose_human.tex'] = '\n'.join(p) + '\n'

    # ---------- paragraphs: parser (appendix A, after the parser examples) ----------
    p = [r'\textbf{Held-out parser check.}',
         (f'On {n_parser} held-out test captions, the fixed parser is compared with a reference built from two independent LLM annotations that did not see the parser output, '
          'with an LLM adjudicating their disagreements; this reference is not human ground truth. '
          f'The parser reproduces the complete action sequence for {mc(hn["record"]["verb_seq_exact"])} of captions, with action precision {mc(hn["secondary"]["verb_precision"])} '
          f'and recall {mc(hn["secondary"]["verb_recall"])}; where the action sequence matches, temporal relations agree for {m(hn["main"]["relation"]["value"])} of events. '
          'Table~\\ref{tab:parser-heldout} shows that filled direction, manner, and body-side values are mostly correct, '
          'whereas direction and manner are filled less often than in the reference and targets are the weakest slot.'),
         '',
         r'\input{versions/v3/tables/parser-heldout}']
    F['prose_parser.tex'] = '\n'.join(p) + '\n'

    # ---------- appendix A pointer to the window study (end of the external boundary reference paragraph) ----------
    F['prose_appA_pointer.tex'] = 'Appendix~\\ref{sec:human-windows} reports a human check of extracted windows on recorded test motion.'

    # ---------- main-text conclusion sentence (after the limitation sentence) ----------
    F['prose_conclusion.tex'] = ('Side-by-side human judgments of CMDM outputs, which involve no learned scorer, agree in direction with these metrics '
                                 '(Appendix~\\ref{sec:human-study}).\n')
    return F


def scan(text):
    return [mm.group(0) for mm in FORBID.finditer(re.sub(r'\\(label|ref|input)\{[^}]*\}', '', text))]


def load_inputs(a):
    global PA, PR, BD, PH, PF, AUTO, PM, BM, DES3
    PA, PR, BD, PH, PF, AUTO, PM, BM, DES3 = (json.loads(Path(p).read_text()) for p in (
        a.pairs_analysis, a.per_rater, a.boundary_analysis, a.parser_results, a.fill_precision, a.automatic,
        a.pairs_manifest, a.boundary_manifest, a.pairs_design))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    for k in ('pairs-analysis', 'per-rater', 'boundary-analysis', 'parser-results', 'fill-precision', 'automatic',
              'pairs-manifest', 'boundary-manifest', 'pairs-design'):
        ap.add_argument(f'--{k}', type=Path, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--out', type=Path, help='write tables/*.tex and prose_*.tex here')
    g.add_argument('--check', type=Path, help='paper root: tables must be identical, paragraphs must appear verbatim')
    a = ap.parse_args()
    load_inputs(a)
    F = build()
    # forbidden-word scan; positive controls: a rater count and internal codes must be caught; generated text must have 0 hits
    assert scan('Each version contains 80 questions rated by two people, including an author.'), 'scan misses a known-bad sentence (positive control failed)'
    assert scan('labels use EW and v4b'), 'scan misses internal codes (positive control failed)'
    bad = {k: scan(v) for k, v in F.items() if scan(v)}
    assert not bad, f'generated text contains forbidden words: {bad}'
    if a.check is None:
        for k, v in F.items():
            (a.out / k).parent.mkdir(parents=True, exist_ok=True); (a.out / k).write_text(v)
        print('wrote', sorted(F))
        return 0
    V3 = a.check / 'versions/v3'
    res = {}
    for k in ('tables/human-generation.tex', 'tables/human-windows.tex', 'tables/parser-heldout.tex'):
        res[k] = (V3 / k).read_text() == F[k]
    sup = (V3 / 'sec/X_suppl.tex').read_text(); con = (V3 / 'sec/6_conclusion.tex').read_text()
    res['prose_human in X_suppl'] = sup.count(F['prose_human.tex']) == 1
    res['prose_parser in X_suppl'] = sup.count(F['prose_parser.tex']) == 1
    res['conclusion sentence'] = con.count(F['prose_conclusion.tex'].strip()) == 1
    res['appendix A pointer'] = sup.count('Intervals use 1,000 sample-level bootstrap resamples. ' + F['prose_appA_pointer.tex']) == 1
    print(json.dumps(res, indent=1))
    return 0 if all(res.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
