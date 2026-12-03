
-- Q1: Revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    AVG(r.amount_inr) AS average_recharge,
    COUNT(DISTINCT r.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;


-- Q2: Subscribers with no successful recharges
SELECT
    s.subscriber_id,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL;


-- Q3: Ranking subscribers by successful recharge total within each city
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_recharge
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_recharge,
    RANK() OVER (
        PARTITION BY city
        ORDER BY total_recharge DESC
    ) AS rank_position,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_recharge DESC
    ) AS dense_rank_position,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_recharge DESC, subscriber_id
    ) AS row_number_position
FROM subscriber_totals
ORDER BY city, row_number_position;


-- Q4: Running successful recharge total for TP00010
SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
