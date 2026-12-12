select
    a.agent_id,
    a.name,
    a.team,
    count(tf.ticket_id) as tickets_assigned,
    count(*) filter (where tf.is_closed) as tickets_closed,
    round(count(*) filter (where tf.is_closed) / nullif(count(tf.ticket_id), 0), 4)
        as close_rate,
    round(avg(tf.resolution_hours), 2) as avg_resolution_hours
from raw.agents a
left join {{ ref('ticket_facts') }} tf on tf.agent_id = a.agent_id
group by a.agent_id, a.name, a.team
