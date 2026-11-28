-- db/schema.sql  (Member 4)
-- Five tables from the shared contract. Run this once in the Supabase SQL editor.
-- Safe to run again: every table uses "if not exists".

-- One row per user.
create table if not exists users (
    user_id text primary key
);

-- One row per venue.
create table if not exists venues (
    venue_id text primary key,
    category text,
    lat      double precision,
    lon      double precision
);

-- One row per check-in (a user visiting a venue at a time, stored in UTC).
create table if not exists check_ins (
    id       bigint generated always as identity primary key,
    user_id  text,
    venue_id text,
    ts       timestamptz
);

-- One row per saved prediction. topk holds the list of predicted venue_ids.
create table if not exists predictions (
    id         bigint generated always as identity primary key,
    user_id    text,
    model      text,
    topk       jsonb,
    created_at timestamptz default now()
);

-- One row per logged event (for example "ui_opened" or "predict_clicked").
create table if not exists access_logs (
    id         bigint generated always as identity primary key,
    event_type text,
    payload    jsonb,
    created_at timestamptz default now()
);

-- Example check (run after the tables exist):
--   select table_name from information_schema.tables
--   where table_schema = 'public'
--     and table_name in ('users','venues','check_ins','predictions','access_logs');
-- It should return 5 rows.
