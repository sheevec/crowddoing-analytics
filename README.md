# CrowdDoing Analytics Dashboard

Volunteer data analytics platform built for [CrowdDoing.world](https://crowddoing.world) — a nonprofit that matches skilled volunteers with social impact microprojects.

This project was developed as part of volunteer data work for CrowdDoing, providing the organization with actionable insights into volunteer engagement, skill-matching effectiveness, and project impact.

## Overview

CrowdDoing connects thousands of volunteers with nonprofits and social enterprises through skill-based microprojects. This analytics platform processes volunteer activity data to surface:

- **Engagement metrics**: Session frequency, hours contributed, retention over time
- **Skill gap analysis**: Where volunteer supply matches or diverges from project demand
- **Cohort retention**: How different cohorts of volunteers engage over 4/8/12 weeks
- **Impact scoring**: Per-volunteer impact based on project outcomes

## Features

### Volunteer Engagement Metrics
- Sessions per volunteer, total hours, last-active date
- Retention rate (volunteers active at 4, 8, 12 weeks after joining)
- Skill diversity index (number of distinct skill categories per volunteer)

### Cohort Retention Analysis
- Weekly cohort construction by join date
- Retention curves at 4/8/12 week marks
- Identifies periods of high/low onboarding success

### Skill Supply vs Demand Analysis
- Aggregates volunteer skill tags from profiles
- Compares against skill requirements in active projects
- Surfaces critical skill gaps the recruitment team can target

### Impact Scoring
- Scores each volunteer based on: number of completed projects, project outcome ratings, skill-match quality
- Normalized 0–100 composite score for volunteer recognition programs

## Repository Structure

```
crowddoing-analytics/
├── README.md
├── requirements.txt
└── src/
    └── volunteer_analytics.py    # Core VolunteerAnalytics class
```

## Quick Start

```python
import pandas as pd
from src.volunteer_analytics import VolunteerAnalytics

# Load your data
volunteers = pd.read_csv('data/volunteers.csv')
sessions   = pd.read_csv('data/sessions.csv')
projects   = pd.read_csv('data/projects.csv')
skills     = pd.read_csv('data/skills.csv')

# Initialize and compute
analytics = VolunteerAnalytics(volunteers, sessions, projects, skills)
summary   = analytics.get_dashboard_summary()

print(summary)
```

## Data Schema

| Table        | Key Columns                                                              |
|--------------|--------------------------------------------------------------------------|
| `volunteers` | `volunteer_id`, `join_date`, `skills` (comma-separated), `city`         |
| `sessions`   | `volunteer_id`, `session_date`, `hours`, `project_id`                   |
| `projects`   | `project_id`, `required_skills`, `outcome_rating`, `status`             |
| `skills`     | `volunteer_id`, `skill_name`, `skill_category`                          |

## Stack

- **Python** 3.10
- **pandas** 2.1.0
- **numpy** 1.24.4
- **matplotlib** 3.8.0
- **Plotly** 5.18.0
- **psycopg2-binary** 2.9.9 (PostgreSQL connector)
- **google-api-python-client** 2.111.0 (Google Sheets integration)
- **google-auth** 2.25.2

## About CrowdDoing

CrowdDoing.world is a global initiative developing a skills-based volunteering system that enables individuals to contribute through microvolunteering. Learn more at [crowddoing.world](https://crowddoing.world).
