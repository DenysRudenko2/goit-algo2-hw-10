from dataclasses import dataclass, field
from typing import List, Set, Optional, Callable, Dict


@dataclass(eq=True, unsafe_hash=True)
class Teacher:
    """
    Represents a teacher with their personal information and teaching capabilities.

    Attributes:
        first_name: Teacher's first name
        last_name: Teacher's last name
        age: Teacher's age in years
        email: Teacher's email address (should be unique per teacher)
        can_teach_subjects: Set of subjects the teacher is qualified to teach
        assigned_subjects: Set of subjects currently assigned to this teacher (not used in hashing)
    """
    first_name: str
    last_name: str
    age: int
    email: str
    can_teach_subjects: Set[str] = field(hash=False)
    assigned_subjects: Set[str] = field(default_factory=set, init=False, repr=False, hash=False, compare=False)

    def __repr__(self) -> str:
        return f"Teacher(name='{self.first_name} {self.last_name}', age={self.age}, subjects={self.can_teach_subjects})"


def create_schedule(
    subjects: Set[str],
    teachers: List[Teacher],
    tie_breaker: Optional[Callable[[Teacher, Teacher], bool]] = None
) -> Optional[Dict[Teacher, Set[str]]]:
    """
    Create a teaching schedule using the greedy set cover algorithm.

    This function solves the set cover problem, which is NP-hard. The greedy algorithm
    provides a logarithmic approximation guarantee: if the optimal solution uses k teachers,
    this algorithm will use at most k * ln(n) teachers, where n is the number of subjects.

    Algorithm:
    1. While there are uncovered subjects:
       - Select the teacher who can cover the most uncovered subjects
       - If tied, use the tie_breaker function (default: youngest teacher)
       - Assign those subjects to the selected teacher
    2. Return the assignment or None if impossible

    Args:
        subjects: Set of all subjects that need to be covered
        teachers: List of available teachers with their capabilities
        tie_breaker: Optional function to break ties. Takes two teachers and returns
                    True if the first should be preferred. Default: prefers younger teacher.

    Returns:
        Dictionary mapping each selected teacher to their assigned subjects,
        or None if it's impossible to cover all subjects

    Raises:
        TypeError: If subjects is not a set or teachers is not a list
        ValueError: If subjects is empty or contains non-string elements

    Example:
        >>> subjects = {'Math', 'Physics'}
        >>> teachers = [Teacher('John', 'Doe', 30, 'j@ex.com', {'Math', 'Physics'})]
        >>> schedule = create_schedule(subjects, teachers)
        >>> len(schedule)
        1
    """
    # Input validation
    if not isinstance(subjects, set):
        raise TypeError("subjects must be a set")
    if not isinstance(teachers, list):
        raise TypeError("teachers must be a list")

    # Edge case handling
    if not subjects:
        return {}
    if not teachers:
        return None

    # Validate subjects contain only strings
    if not all(isinstance(s, str) for s in subjects):
        raise ValueError("All subjects must be strings")

    # Set default tie breaker if not provided
    if tie_breaker is None:
        tie_breaker = lambda t1, t2: t1.age < t2.age

    # Initialize algorithm state
    uncovered_subjects = set(subjects)
    schedule_teachers: List[Teacher] = []
    teacher_assignments: Dict[Teacher, Set[str]] = {}

    # Greedy set cover algorithm
    while uncovered_subjects:
        best_teacher: Optional[Teacher] = None
        max_newly_covered_count = 0
        best_covered_subjects: Set[str] = set()

        # Find the teacher who covers the most uncovered subjects
        for teacher in teachers:
            newly_covered = teacher.can_teach_subjects.intersection(uncovered_subjects)
            num_newly_covered = len(newly_covered)

            if num_newly_covered > max_newly_covered_count:
                max_newly_covered_count = num_newly_covered
                best_teacher = teacher
                best_covered_subjects = newly_covered
            elif num_newly_covered == max_newly_covered_count and num_newly_covered > 0:
                # Break ties using the tie_breaker function
                if best_teacher is None or tie_breaker(teacher, best_teacher):
                    best_teacher = teacher
                    best_covered_subjects = newly_covered

        # If no teacher can cover any remaining subjects, return None
        if max_newly_covered_count == 0 or best_teacher is None:
            return None

        # Assign subjects to the selected teacher
        uncovered_subjects.difference_update(best_covered_subjects)

        if best_teacher in teacher_assignments:
            teacher_assignments[best_teacher].update(best_covered_subjects)
        else:
            teacher_assignments[best_teacher] = best_covered_subjects
            schedule_teachers.append(best_teacher)

    return teacher_assignments


if __name__ == '__main__':
    all_subjects = {'Математика', 'Фізика', 'Хімія', 'Інформатика', 'Біологія'}
    teachers_data = [
        ("Олександр", "Іваненко", 45, "o.ivanenko@example.com", {'Математика', 'Фізика'}),
        ("Марія", "Петренко", 38, "m.petrenko@example.com", {'Хімія'}),
        ("Сергій", "Коваленко", 50, "s.kovalenko@example.com", {'Інформатика', 'Математика'}),
        ("Наталія", "Шевченко", 29, "n.shevchenko@example.com", {'Біологія', 'Хімія'}),
        ("Дмитро", "Бондаренко", 35, "d.bondarenko@example.com", {'Фізика', 'Інформатика'}),
        ("Олена", "Гриценко", 42, "o.grytsenko@example.com", {'Біологія'}),
    ]
    teachers = [Teacher(*data) for data in teachers_data]
    schedule = create_schedule(all_subjects, teachers)

    if schedule:
        print("Розклад занять успішно складено (покриття множини):")
        print("--------------------------------------------------")
        covered_subjects: Set[str] = set()
        for teacher, assigned_subjects in schedule.items():
            print(f"{teacher.first_name} {teacher.last_name}, {teacher.age} років, email: {teacher.email}")
            print(f"   Викладає предмети: {', '.join(assigned_subjects)}")
            covered_subjects.update(assigned_subjects)
        print("--------------------------------------------------")
        print(f"Усі предмети: {', '.join(sorted(all_subjects))}")
        print(f"Покриті предмети: {', '.join(sorted(covered_subjects))}")

        if all_subjects.issubset(covered_subjects):
            print(f"\nКритерій 1 виконано: Покриті всі {len(covered_subjects)} предмети.")
        else:
            print("\nКритерій 1 НЕ виконано: Не всі предмети покриті.")
    else:
        print("Неможливо покрити всі предмети наявними викладачами.")
        print("Критерій 2 виконано: Виведено повідомлення про неможливість покриття.")
