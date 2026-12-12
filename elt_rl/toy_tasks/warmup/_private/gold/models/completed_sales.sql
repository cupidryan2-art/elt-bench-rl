select
    region,
    count(*) filter (where status = 'completed') as completed_orders,
    round(coalesce(sum(amount) filter (where status = 'completed'), 0), 2)
        as completed_amount
from raw.orders
group by region
