-- 002_run_status.sql
-- Honest divergence handling for the "runs" table.
--
-- Before this migration a diverged run was stored with the sentinel value
-- 1,000,000 in mse/mae/r2, which reads like a real result. After it, a diverged
-- run has status = 'diverged' and NULL metrics, and every run keeps its
-- per-epoch loss curve so the UI can plot it later.
--
-- Idempotent: safe to run more than once. Apply AFTER 001_init.sql
-- (Supabase dashboard -> SQL Editor -> New query -> paste -> Run).

alter table runs add column if not exists status text not null default 'converged';
alter table runs add column if not exists loss_history jsonb;

alter table runs alter column mse drop not null;
alter table runs alter column mae drop not null;
alter table runs alter column r2 drop not null;

-- Re-label rows written by the old sentinel behaviour.
update runs
   set status = 'diverged',
       mse = null,
       mae = null,
       r2  = null
 where status = 'converged'
   and (mse >= 1000000 or mae >= 1000000 or r2 >= 1000000);

alter table runs drop constraint if exists runs_status_check;
alter table runs add constraint runs_status_check
    check (status in ('converged', 'diverged'));

create index if not exists idx_runs_status on runs (status);
