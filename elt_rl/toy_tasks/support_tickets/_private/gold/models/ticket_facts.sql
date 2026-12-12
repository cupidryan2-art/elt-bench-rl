with ev as (
    select ticket_id, count(*) as n from raw.ticket_events group by ticket_id
)
select
    t.ticket_id,
    t.agent_id,
    t.priority,
    t.closed_at is not null as is_closed,
    round(date_diff('minute', cast(t.opened_at as timestamp),
                    cast(t.closed_at as timestamp)) / 60.0, 2) as resolution_hours,
    coalesce(ev.n, 0) as num_events
from raw.tickets t
left join ev on ev.ticket_id = t.ticket_id
