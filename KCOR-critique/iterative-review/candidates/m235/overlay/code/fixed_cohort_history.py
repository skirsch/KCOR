"""Validate original fixed-cohort components before any grouping."""
import os
import numpy as np
import pandas as pd

def risk_history_policy(layout="disjoint"):
    """Default to death-only; nondeath exits require an explicit opt-in."""
    if layout not in ("disjoint", "table8"):
        raise ValueError(f"Unknown KCOR_BOOTSTRAP_LAYOUT: {layout}")
    policy = os.environ.get("KCOR_RISK_HISTORY_POLICY", "death_only")
    if policy not in ("death_only", "allow_exits"):
        raise ValueError(f"Unknown KCOR_RISK_HISTORY_POLICY: {policy}")
    if layout == "table8" and policy != "death_only":
        raise ValueError("Overlapping Table 8 layout requires death-only accounting")
    return policy


def aggregate_scope(layout="disjoint"):
    """Declare whether supplied inclusive totals partition the displayed strata."""
    scope = os.environ.get("KCOR_AGGREGATE_SCOPE", "exhaustive")
    if scope not in ("exhaustive", "partial"):
        raise ValueError(f"Unknown KCOR_AGGREGATE_SCOPE: {scope}")
    if layout == "table8" and scope != "exhaustive":
        raise ValueError("Table 8 requires the declared overlapping layout")
    return scope


def weekly_horizon(frame, start, layout="disjoint"):
    """Use only supported weekly dates when determining the analysis horizon."""
    dates = frame.DateDied
    if layout == "disjoint" and frame.YearOfBirth.isin([-2, -60]).any():
        rejected, _ = aggregate_reconciliation(frame, aggregate_scope(layout))
        if rejected:
            supported = ~pd.MultiIndex.from_frame(frame[["YearOfBirth", "Dose"]]).isin(rejected)
            if supported.any():
                dates = dates[supported]
    calendar = dates[dates.sub(pd.Timestamp(start)).mod(pd.Timedelta(weeks=1)).eq(pd.Timedelta(0))]
    return calendar.max()


def aggregate_reconciliation(frame, scope="exhaustive", *, failure_dates=None):
    """Return invalid total histories and totals unsupported by joint resampling.

    A sole total is a population in its own right. With displayed components,
    the exhaustive converter layout requires equality, allowing fractional
    floating-point roundoff only. An explicitly
    partial extract may contain a larger, internally valid supplied total;
    its missing member strata cannot be jointly resampled.
    """
    aggregate = frame[frame.YearOfBirth.isin([-2,-60])]
    base = frame[~frame.YearOfBirth.isin([-2,-60])]
    invalid = {}
    unsupported = set()
    if aggregate.empty:
        return invalid, unsupported
    cols = ["Alive","Dead"]
    def count_tolerance(a, *inputs):
        # Integer counts retain exact reconciliation. Fractional expected
        # counts permit only a few ulps of floating-point arithmetic error.
        if all(np.array_equal(x,np.floor(x)) for x in inputs):
            return np.zeros_like(a)
        scale=np.maximum.reduce([np.ones_like(a),np.abs(a),*[np.abs(x) for x in inputs]])
        return 16*np.finfo(float).eps*scale

    def feasible(counts, *operands):
        """Check a difference of histories, allowing only fractional roundoff."""
        a=np.asarray(counts,dtype=float)
        inputs=[np.asarray(x,dtype=float) for x in operands]
        if not np.isfinite(a).all() or any(not np.isfinite(x).all() for x in inputs):
            return False
        # Integer input counts remain exact; fractional differences can lose
        # a few ulps when the original population totals are subtracted.
        tol=count_tolerance(a,*inputs)
        if np.any(a < -tol):
            return False
        alive,dead=a[:,0],a[:,1]
        if np.any(dead-alive>tol[:,0]+tol[:,1]):
            return False
        loss=alive[:-1]-dead[:-1]-alive[1:]
        loss_tol=tol[:-1,0]+tol[:-1,1]+tol[1:,0]
        return not np.any(loss < -loss_tol) and (risk_history_policy()=="allow_exits" or not np.any(np.abs(loss)>loss_tol))

    for (age,dose), template in aggregate.groupby(["YearOfBirth","Dose"],sort=False) if not base.empty else []:
        key=(age,dose)
        source=base[base.Dose.eq(dose)]
        if age==-60:
            source=source[source.YearOfBirth.ge(1960)]
        reason=None
        failure_date = template.DateDied.min()
        if template.DateDied.duplicated().any():
            failure_date = template.loc[template.DateDied.duplicated(keep=False), "DateDied"].min()
            reason="duplicate supplied aggregate week"
        elif ("Sex" in template and not template.Sex.eq("O").all() and (source.Sex.nunique()!=1 or not template.Sex.eq(source.Sex.iloc[0]).all())):
            reason="unexpected supplied aggregate sex layout"
        elif "DCCI" in template and not template.DCCI.eq(-1).all() and (source.DCCI.nunique()!=1 or not template.DCCI.eq(source.DCCI.iloc[0]).all()):
            reason="unexpected supplied aggregate comorbidity layout"
        elif ((base.YearOfBirth<=0)&(base.YearOfBirth!=-1)).any():
            reason="unrecognized overlapping strata with converter totals"
        else:
            observed=template.set_index("DateDied")[cols].sort_index()
            expected=source.groupby("DateDied")[cols].sum().sort_index()
            observed,expected=observed.align(expected,fill_value=0)
            a,b=observed.to_numpy(float),expected.to_numpy(float)
            discrepant = (~np.isfinite(a) | ~np.isfinite(b) | (np.abs(a-b)>count_tolerance(a-b,a,b))).any(axis=1)
            if discrepant.any():
                failure_date = observed.index[discrepant][0]
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                reason="nonfinite supplied or component counts"
            elif np.any(np.abs(a-b)>count_tolerance(a-b,a,b)):
                if scope=="partial":
                    if not feasible(a-b,a,b):
                        reason="supplied partial total has an inconsistent undisplayed population"
                    else:
                        unsupported.add(key)
                else:
                    reason=f"aggregate {age} does not match disjoint source counts"
        if reason:
            invalid[key]=[(key,reason)]
            unsupported.add(key)
            if failure_dates is not None:
                failure_dates[key] = failure_date
    # All ages includes the known-born-1960+ subtotal. Validate both the
    # complementary population and its remainder after displayed older and
    # unknown-birth-year cells (the latter are outside the known-1960+ subtotal).
    # This check also applies when the workbook contains only the nested totals.
    for dose,group in aggregate.groupby("Dose",sort=False):
        all_rows=group[group.YearOfBirth.eq(-2)]
        young_rows=group[group.YearOfBirth.eq(-60)]
        if all_rows.empty or young_rows.empty:
            continue
        keys=[(-2,dose),(-60,dose)]
        reason=None
        failure_date = group.DateDied.min()
        if all_rows.DateDied.duplicated().any() or young_rows.DateDied.duplicated().any():
            duplicates = [part.loc[part.DateDied.duplicated(keep=False), "DateDied"].min()
                          for part in (all_rows, young_rows) if part.DateDied.duplicated().any()]
            failure_date = min(duplicates)
            reason="duplicate week prevents nested aggregate reconciliation"
        else:
            full=all_rows.set_index("DateDied")[cols].sort_index()
            young=young_rows.set_index("DateDied")[cols].sort_index()
            full,young=full.align(young,fill_value=0)
            remainder=full-young
            known_outside=base[base.Dose.eq(dose)&((base.YearOfBirth.eq(-1))|((base.YearOfBirth>0)&(base.YearOfBirth<1960)))]
            outside=known_outside.groupby("DateDied")[cols].sum().sort_index()
            remainder,outside=remainder.align(outside,fill_value=0)
            # Use the original operands for roundoff scales, not only the
            # potentially small cancellation remainder.
            full=full.reindex(remainder.index,fill_value=0)
            young=young.reindex(remainder.index,fill_value=0)
            if not feasible(remainder,full,young) or not feasible(remainder-outside,full,young,outside):
                reason="incompatible nested inclusive totals or complementary risk/death history"
                if failure_dates is not None:
                    for end in range(1, len(remainder) + 1):
                        rows = slice(0, end)
                        if not (feasible(remainder.iloc[rows], full.iloc[rows], young.iloc[rows])
                                and feasible((remainder-outside).iloc[rows], full.iloc[rows], young.iloc[rows], outside.iloc[rows])):
                            failure_date = remainder.index[end-1]
                            break
        if reason:
            # In an exhaustive extract an exact independently reconciled total
            # remains identified by the complete disjoint population.
            affected=keys
            if scope=="exhaustive" and not base.empty and sum(k in invalid for k in keys)==1:
                affected=[k for k in keys if k in invalid]
            for key in affected:
                invalid.setdefault(key,[]).append((key,reason))
                unsupported.add(key)
                if failure_dates is not None:
                    failure_dates[key] = min(failure_date, failure_dates.get(key, failure_date))
    return invalid,unsupported


def missing_known_younger_totals(frame, start, horizon, invalid):
    """Reconstruct a missing dose of an explicitly represented exhaustive subtotal."""
    from source_age_bands import is_source_age_key

    supplied = frame.loc[frame.YearOfBirth.eq(-60)]
    if supplied.empty or is_source_age_key(frame.YearOfBirth).any():
        return frame.iloc[:0]
    source = frame.loc[frame.YearOfBirth.ge(1960) & ~frame.Dose.isin(supplied.Dose)]
    bad_doses = {dose for age, dose in invalid if age >= 1960}
    source = source.loc[~source.Dose.isin(bad_doses)]
    if source.empty:
        return frame.iloc[:0]
    count_cols = ["Alive", "Dead"] + (["Dead_COVID"] if "Dead_COVID" in source else [])
    calendar = pd.date_range(start, horizon, freq="7D")
    groups = []
    for dose, cells in source.groupby("Dose"):
        totals = cells.groupby("DateDied")[count_cols].sum().sort_index()
        if totals.index[0] != calendar[0]:
            continue
        # Only a completely exhausted subtotal may omit its all-zero suffix.
        if not totals.index.equals(calendar[:len(totals)]):
            continue
        if len(totals) < len(calendar):
            if totals.Alive.iloc[-1] != totals.Dead.iloc[-1]:
                continue
            totals = totals.reindex(calendar, fill_value=0)
        totals.index.name = "DateDied"
        totals = totals.reset_index()
        totals["ISOweekDied"] = totals.DateDied.dt.strftime("%G-%V")
        totals["YearOfBirth"], totals["Dose"] = -60, dose
        if "Sex" in frame:
            totals["Sex"] = "O"
        if "DCCI" in frame:
            totals["DCCI"] = -1
        groups.append(totals)
    return pd.concat(groups, ignore_index=True) if groups else frame.iloc[:0]


def component_calendar_breaks(frame, start, horizon, failures, layout, weekly_gaps=None, history_reasons=None):
    """First unsupported date for an age/dose with a missing source component."""
    possible = {
        tuple(key) for problems in failures.values() for key, reason in problems
        if reason in {"missing or duplicate component week", "truncated positive-risk component",
                      "inconsistent age-shift source-row multiplicity", "invalid component risk/death counts",
                      "unexplained component risk-set increase",
                      "component violates death-only accounting (unexplained nondeath loss)"}
    }
    if not possible:
        return {}
    calendar = pd.date_range(start, horizon, freq="7D")
    keys = ["YearOfBirth", "Dose"] + [c for c in ("Sex", "DCCI") if c in frame]
    result = {}
    for key, group in frame.groupby(keys, dropna=False, sort=False):
        if key not in possible:
            continue
        counts = group.DateDied.value_counts().reindex(calendar, fill_value=0)
        unsupported = counts.ne(counts.max() if layout == "table8" else 1)
        latest = group.sort_values("DateDied").iloc[-1]
        if latest.Alive == latest.Dead:
            unsupported &= counts.index <= latest.DateDied
        alive = pd.to_numeric(group.Alive, errors="coerce")
        dead = pd.to_numeric(group.Dead, errors="coerce")
        invalid = ~np.isfinite(alive) | ~np.isfinite(dead) | alive.lt(0) | dead.lt(0) | dead.gt(alive)
        unsupported |= counts.index.isin(group.loc[invalid, "DateDied"])
        pair = key[:2]
        dates = set(unsupported[unsupported].index)
        if weekly_gaps is not None and dates:
            weekly_gaps.setdefault(pair, set()).update(dates)
        ordered = group.groupby("DateDied")[["Alive", "Dead"]].sum().sort_index()
        openings, deaths = ordered.Alive.to_numpy(float), ordered.Dead.to_numpy(float)
        delta = openings[1:] - (openings[:-1] - deaths[:-1])
        tol = (0. if np.all(openings == np.floor(openings)) and np.all(deaths == np.floor(deaths))
               else 1e-9 * np.maximum(1., np.abs(openings[:-1])))
        increases = delta > tol
        invalid_transitions = np.abs(delta) > tol if risk_history_policy(layout) == "death_only" else increases
        adjacent = np.diff(ordered.index.to_numpy()) == np.timedelta64(7, "D")
        transition_dates = ordered.index[1:][adjacent & invalid_transitions]
        if len(transition_dates) and (not dates or transition_dates[0] < min(dates)):
            date = transition_dates[0]
            if history_reasons is not None and (pair not in result or date < result[pair]):
                index = ordered.index.get_loc(date) - 1
                history_reasons[pair] = "unexplained_risk_set_increase" if increases[index] else "death_only_accounting_failure"
        elif dates:
            date = min(dates)
            if history_reasons is not None and (pair not in result or date < result[pair]):
                history_reasons.pop(pair, None)
        else:
            continue
        result[pair] = min(date, result.get(pair, date))
    return result


def invalid_components(frame, start, horizon=None, layout="disjoint"):
    """Return (age, dose) groups containing an invalid source history.

    A positive residual risk set cannot silently disappear before the sheet
    horizon. A contiguous suffix missing after complete exhaustion is allowed.
    Death-only accounting is the default. The disjoint exit-capable sensitivity
    mode explicitly permits nondeath exits. Unexplained increases
    and missing weeks are not. Fractional expected counts are permitted here
    (the person bootstrap independently requires integer history cells).
    """
    policy=risk_history_policy(layout)
    if frame.empty:
        return {}
    start=pd.Timestamp(start)
    horizon=pd.Timestamp(horizon if horizon is not None else weekly_horizon(frame, start, layout))
    keys=["YearOfBirth","Dose"]+[c for c in ("Sex","DCCI") if c in frame]
    bad={}
    if layout=="table8":
        # Known age-shift input has intentionally relabelled overlapping rows,
        # without original constituent IDs. Combine indistinguishable rows only;
        # preserve identifiable sex/DCCI histories until validation is complete.
        for key,g in frame.groupby(keys,sort=False,dropna=False):
            counts=g.groupby("DateDied").size()
            if counts.nunique()>1:
                bad.setdefault(tuple(key[:2]),[]).append((tuple(key),"inconsistent age-shift source-row multiplicity"))
            a = pd.to_numeric(g.Alive, errors="coerce").to_numpy(float)
            d = pd.to_numeric(g.Dead, errors="coerce").to_numpy(float)
            if not (np.isfinite(a).all() and np.isfinite(d).all()) or np.any(a < 0) or np.any(d < 0) or np.any(d > a):
                bad.setdefault(tuple(key[:2]), []).append((tuple(key), "invalid component risk/death counts"))
        frame=frame.groupby(keys+["DateDied"],as_index=False,dropna=False)[["Alive","Dead"]].sum()

    for key,g in frame.groupby(keys,sort=False,dropna=False):
        x=g.sort_values("DateDied")
        dates=pd.DatetimeIndex(x.DateDied)
        a=pd.to_numeric(x.Alive,errors="coerce").to_numpy(float)
        d=pd.to_numeric(x.Dead,errors="coerce").to_numpy(float)
        tol=1e-9*np.maximum(1.,np.abs(a))
        if np.all(a == np.floor(a)) and np.all(d == np.floor(d)):
            tol = np.zeros_like(a)
        reason=None
        if dates.has_duplicates or dates[0]!=start or not np.all(np.diff(dates.values)==np.timedelta64(7,"D")):
            reason="missing or duplicate component week"
        elif not (np.isfinite(a).all() and np.isfinite(d).all()) or np.any(a<0) or np.any(d<0) or np.any(d-a>tol):
            reason="invalid component risk/death counts"
        elif np.any(a[1:]>a[:-1]-d[:-1]+tol[:-1]):
            reason="unexplained component risk-set increase"
        elif policy=="death_only" and np.any(np.abs(a[1:]-(a[:-1]-d[:-1]))>tol[:-1]):
            reason="component violates death-only accounting (unexplained nondeath loss)"
        elif dates[-1]<horizon and a[-1]-d[-1]>tol[-1]:
            reason="truncated positive-risk component"
        if reason:
            bad.setdefault(tuple(key[:2]),[]).append((tuple(key),reason))
    if layout=="table8":
        # The 1960 label is an inclusive population containing both the
        # 1940 and 1950 pseudo-cohorts, not a third disjoint population.
        # An impossible remainder invalidates the inclusive history (and its
        # direct aggregate and pooled contrasts), not the constituent histories
        # or comparisons between other doses. Validate each dose independently
        # because point reporting can request fewer than all three doses.
        grouped=frame.groupby(["YearOfBirth","Dose","DateDied"])[["Alive","Dead"]].sum()
        for dose in frame.loc[frame.YearOfBirth.eq(1960),"Dose"].unique():
            keys=[(age,dose) for age in (1940,1950,1960)]
            if any(key in bad for key in keys):
                # Component-level failures already have their own diagnostic.
                # A missing/invalid history is not evidence of a negative
                # remainder in an otherwise independently valid total.
                continue
            group=grouped[grouped.index.get_level_values("Dose")==dose]
            try:
                overlap_history_cells(group,start,horizon,doses=(dose,))
                if {"Sex", "DCCI"}.issubset(frame):
                    part = frame[frame.Dose.eq(dose) & frame.YearOfBirth.isin((1940,1950,1960))]
                    joint = ["Sex", "DCCI"]
                    partitions = [set(part.loc[part.YearOfBirth.eq(age), joint].itertuples(index=False, name=None))
                                  for age in (1940,1950,1960)]
                    # A wholly pooled sex or DCCI margin is not a detailed partition.
                    # Otherwise, union the detailed categories, including structural zeros.
                    labels = set.union(*partitions)
                    compatible = all(cells for cells in partitions) and all(
                        not any({cell[i] for cell in cells} == {pooled} for cells in partitions)
                        or {cell[i] for cell in labels} == {pooled}
                        for i, pooled in enumerate(("O", -1)))
                    if compatible and len(labels) > 1:
                        for cell, subset in part.groupby(joint, dropna=False):
                            partition = subset.groupby(["YearOfBirth","Dose","DateDied"])[["Alive","Dead"]].sum()
                            for age in (1940, 1950, 1960):
                                if age not in partition.index.get_level_values("YearOfBirth"):
                                    missing = pd.MultiIndex.from_product([[age], [dose], pd.date_range(start, horizon, freq="7D")], names=partition.index.names)
                                    partition = pd.concat([partition, pd.DataFrame(0, index=missing, columns=["Alive", "Dead"])])
                            try:
                                overlap_history_cells(partition, start, horizon, doses=(dose,))
                            except ValueError as exc:
                                raise ValueError(f"invalid overlapping sex/comorbidity history {cell}: {exc}") from exc
                if "Sex" in frame:
                    # The declared construction preserves sex. Validate before
                    # pooling when the three age histories have comparable sex
                    # representations. An absent sex in a disjoint subgroup
                    # is a structural zero, not an absent weekly observation.
                    part=frame[frame.Dose.eq(dose)&frame.YearOfBirth.isin((1940,1950,1960))].copy()
                    part["Sex"]=part["Sex"].fillna("O")
                    sex_sets=[set(part.loc[part.YearOfBirth.eq(age),"Sex"]) for age in (1940,1950,1960)]
                    # A pooled-only representation is not a comparable
                    # partition of another group's detailed sex counts.
                    pooled_only=any(s=={"O"} for s in sex_sets) and any(s-{"O"} for s in sex_sets)
                    if pooled_only and "O" in sex_sets[2] and sex_sets[2] != {"O"}:
                        calendar = pd.date_range(start, horizon, freq="7D")
                        cells = {}
                        for (age, sex), stratum in part.groupby(["YearOfBirth", "Sex"], sort=False):
                            counts = stratum.groupby("DateDied")[["Alive", "Dead"]].sum().reindex(calendar, fill_value=0)
                            cells[age, sex] = np.r_[counts.Dead.to_numpy(), counts.Alive.iloc[-1]-counts.Dead.iloc[-1]]
                        zeros = np.zeros(len(calendar) + 1)
                        deficits = zeros.copy()
                        for sex in set.union(*sex_sets) - {"O"}:
                            supply = cells.get((1960, sex), zeros)
                            demand = cells.get((1940, sex), zeros) + cells.get((1950, sex), zeros)
                            deficits += np.maximum(demand - supply, 0)
                        unknown = cells.get((1960, "O"), zeros)
                        tolerance = 16*np.finfo(float).eps*np.maximum(1, np.abs(unknown))
                        if np.any(deficits - unknown > tolerance):
                            raise ValueError("invalid overlapping sex-specific history: insufficient inclusive unknown-sex capacity")
                    if not pooled_only or "O" not in sex_sets[2]:
                        # With a resolved inclusive group, each resolved
                        # subgroup must fit within its own sex's cells. The
                        # all-sex reconciliation above checks total capacity
                        # for any subgroup whose sex counts were pooled.
                        if pooled_only:
                            pooled_ages = [age for age, sexes in zip((1940, 1950), sex_sets[:2]) if sexes == {"O"}]
                            part = part.loc[~part.YearOfBirth.isin(pooled_ages)]
                        dates=pd.date_range(start,horizon,freq="7D")
                        for sex,sg in part.groupby("Sex",dropna=False):
                            sub=sg.groupby(["YearOfBirth","Dose","DateDied"])[["Alive","Dead"]].sum()
                            for age in (1940,1950,1960):
                                if age not in sub.index.get_level_values("YearOfBirth"):
                                    idx=pd.MultiIndex.from_product([[age],[dose],dates],names=sub.index.names)
                                    sub=pd.concat([sub,pd.DataFrame(0,index=idx,columns=["Alive","Dead"])])
                            try:
                                overlap_history_cells(sub,start,horizon,doses=(dose,))
                            except ValueError as exc:
                                raise ValueError(f"invalid overlapping sex-specific history ({sex}): {exc}") from exc
            except ValueError as exc:
                key=(1960,dose)
                bad.setdefault(key,[]).append((key,str(exc)))
    return bad


def rectangular_overlap_counts(group, start, horizon, doses=(0,1,2)):
    """Build the declared Table 8 rectangle after source-history validation.

    Only omitted trailing zeros following verified complete exhaustion are
    inserted. An absent group, interior gap or remaining risk is an error.
    """
    dates=pd.date_range(start,horizon,freq="7D")
    idx=pd.MultiIndex.from_product([[1940,1950,1960],doses,dates],names=["YearOfBirth","Dose","DateDied"])
    if group.index.has_duplicates or not group.index.isin(idx).all():
        raise ValueError("unexpected overlapping age-shift layout")
    result=group.reindex(idx)
    for age in (1940,1950,1960):
        for dose in doses:
            cells=result.loc[(age,dose)]
            missing=cells.isna().any(axis=1).to_numpy()
            if not missing.any():continue
            first=int(np.flatnonzero(missing)[0])
            if first==0 or not missing[first:].all() or not cells.iloc[first:].isna().all().all():
                raise ValueError("incomplete overlapping histories")
            last=cells.iloc[first-1]
            if last.Alive!=last.Dead:
                raise ValueError("truncated positive-risk overlapping history")
            result.loc[(age,dose,dates[first:]),["Alive","Dead"]]=0
    if result.isna().any().any():raise ValueError("incomplete overlapping histories")
    return dates,result


def overlap_history_cells(group, start, horizon, doses=(0,1,2)):
    """Reconstruct disjoint death-week and final-survivor cells for Table 8.

    A nonnegative residual death/survivor history is both necessary and
    sufficient for the declared nested layout, given death-only accounting
    in each supplied group. Integer counts must reconcile exactly; fractional
    expected counts used by point reporting allow only floating-point roundoff.
    The person bootstrap separately requires integer raw counts.
    """
    dates,v=rectangular_overlap_counts(group,start,horizon,doses)
    a=v.Alive.to_numpy().reshape(3,len(doses),-1)
    d=v.Dead.to_numpy().reshape(3,len(doses),-1)
    if not (np.isfinite(a).all() and np.isfinite(d).all()) or np.any(a<0) or np.any(d<0):
        raise ValueError("invalid overlapping history counts")
    integral=np.all(a==np.floor(a)) and np.all(d==np.floor(d))
    def tolerance(*operands):
        if integral:return np.zeros_like(operands[0])
        scale=np.maximum.reduce([np.ones_like(operands[0]),*[np.abs(x) for x in operands]])
        return 16*np.finfo(float).eps*scale
    if np.any(np.abs(a[:,:,:-1]-d[:,:,:-1]-a[:,:,1:])>tolerance(a[:,:,:-1],d[:,:,:-1],a[:,:,1:])):
        raise ValueError("overlap requires death-only accounting")
    survivors=(a-d)[:,:,-1:]
    if np.any(d-a>tolerance(a,d)):
        raise ValueError("invalid overlapping history counts")
    cells=np.concatenate([d,survivors],axis=2)
    # Preserve the scales of the original survivor operands, since the
    # survivor counts may be the small difference of large stock/event counts.
    scale=np.concatenate([np.abs(d),np.maximum(np.abs(a[:,:,-1:]),np.abs(d[:,:,-1:]))],axis=2)
    remainder=cells[2]-cells[0]-cells[1]
    if np.any(remainder < -tolerance(scale[0],scale[1],scale[2])):
        raise ValueError("invalid overlapping history counts: negative residual deaths or final survivors under death-only accounting")
    cells[2]=np.maximum(remainder,0)
    cells[:2]=np.maximum(cells[:2],0)
    return dates,cells
