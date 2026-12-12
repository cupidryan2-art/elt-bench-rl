select
    team,
    count(*) as num_agents,
    sum(tickets_assigned) as total_tickets,
    round(sum(tickets_closed) / sum(tickets_assigned), 4) as team_close_rate
from {{ ref('agent_performance') }}
group by team
