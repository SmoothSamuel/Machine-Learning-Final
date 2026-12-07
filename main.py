import pygame, sys, random
import cv2
from game import Game
from eye_blink_input import BlinkFireGate, EyeBlinkInput

pygame.init()

SCREEN_WIDTH = 750
SCREEN_HEIGHT = 700
OFFSET = 50
GAME_VIEW_WIDTH = SCREEN_WIDTH + OFFSET
PREVIEW_PANEL_WIDTH = 400
PREVIEW_WIDTH = 360
PREVIEW_HEIGHT = 270
PREVIEW_X = GAME_VIEW_WIDTH + 20

GREY = (29, 29, 27)
YELLOW = (243, 216, 63)

font = pygame.font.Font("Font/monogram.ttf", 40)
control_font = pygame.font.Font("Font/monogram.ttf", 22)
level_surface = font.render("LEVEL 01", False, YELLOW)
game_over_surface = font.render("GAME OVER", False, YELLOW)
score_text_surface = font.render("SCORE", False, YELLOW)
highscore_text_surface = font.render("HIGH-SCORE", False, YELLOW)

screen = pygame.display.set_mode(
    (GAME_VIEW_WIDTH + PREVIEW_PANEL_WIDTH, SCREEN_HEIGHT + 2 * OFFSET)
)
pygame.display.set_caption("Eye-Controlled Space Invaders - Test View")

clock = pygame.time.Clock()

try:
    eye_input = EyeBlinkInput()
except (RuntimeError, ValueError) as error:
    print(f"Eye control could not start: {error}", file=sys.stderr)
    pygame.quit()
    sys.exit(1)

game = Game(SCREEN_WIDTH, SCREEN_HEIGHT, OFFSET)
blink_fire_gate = BlinkFireGate(confirmation_frames=2)

SHOOT_LASER = pygame.USEREVENT
pygame.time.set_timer(SHOOT_LASER, 1000)

MYSTERYSHIP = pygame.USEREVENT + 1
pygame.time.set_timer(MYSTERYSHIP, random.randint(4000,8000))


def eye_label(is_closed):
    if is_closed is None:
        return "UNCERTAIN"
    return "CLOSED" if is_closed else "OPEN"


def eye_label_color(is_closed):
    if is_closed is None:
        return (180, 180, 180)
    return (0, 190, 255) if is_closed else (0, 220, 0)


while True:
    try:
        eye_frame = eye_input.read()
    except RuntimeError as error:
        print(f"Eye control stopped: {error}", file=sys.stderr)
        break

    left_eye_closed = eye_frame.left_closed
    right_eye_closed = eye_frame.right_closed
    both_eyes_closed = left_eye_closed is True and right_eye_closed is True
    fire_blink = blink_fire_gate.update(left_eye_closed, right_eye_closed)
    if left_eye_closed is None or right_eye_closed is None:
        eye_status = "NO FACE / UNCERTAIN"
    elif both_eyes_closed:
        eye_status = "BOTH CLOSED"
    elif left_eye_closed:
        eye_status = "LEFT CLOSED"
    elif right_eye_closed:
        eye_status = "RIGHT CLOSED"
    else:
        eye_status = "OPEN"

    if fire_blink:
        if game.run:
            game.spaceship_group.sprite.shoot_laser()
        else:
            game.reset()

    #Checking for events
    quit_requested = False
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            quit_requested = True
            break
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                game.adjust_music_volume(-0.1)
            elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                game.adjust_music_volume(0.1)
        if event.type == SHOOT_LASER and game.run:
            game.alien_shoot_laser()

        if event.type == MYSTERYSHIP and game.run:
            game.create_mystery_ship()
            pygame.time.set_timer(MYSTERYSHIP, random.randint(4000,8000))

        keys = pygame.key.get_pressed()
        if keys[pygame.K_SPACE] and game.run == False:
            game.reset()

    if quit_requested:
        break

    #Updating
    if game.run:
        game.spaceship_group.update(left_eye_closed, right_eye_closed)
        game.move_aliens()
        game.alien_lasers_group.update()
        game.mystery_ship_group.update()
        game.check_for_collisions()

    #Drawing
    screen.fill(GREY)

    #UI
    pygame.draw.rect(screen, YELLOW, (10, 10, 780, 780), 2, 0, 60, 60, 60, 60)
    pygame.draw.line(screen, YELLOW, (25, 730), (775, 730), 3)

    if game.run:
        screen.blit(level_surface, (570, 740, 50, 50))
    else:
        screen.blit(game_over_surface, (570, 740, 50, 50))

    x = 50
    for life in range(game.lives):
        screen.blit(game.spaceship_group.sprite.image, (x, 745))
        x += 50

    screen.blit(score_text_surface, (50, 15, 50, 50))
    formatted_score = str(game.score).zfill(5)
    score_surface = font.render(formatted_score, False, YELLOW)
    screen.blit(score_surface, (50, 40, 50, 50))
    screen.blit(highscore_text_surface, (550, 15, 50, 50))
    formatted_highscore = str(game.highscore).zfill(5)
    highscore_surface = font.render(formatted_highscore, False, YELLOW)
    screen.blit(highscore_surface, (625, 40, 50, 50))
    volume_surface = font.render(f"MUSIC {round(game.music_volume * 100)}%  (- / +)", False, YELLOW)
    screen.blit(volume_surface, (280, 740))
    input_mode = "PYTORCH" if eye_frame.model_enabled else "EAR BASELINE"
    control_surface = control_font.render(
        f"{input_mode}  EYES: {eye_status}   WINK: MOVE   BLINK: FIRE", False, YELLOW
    )
    screen.blit(control_surface, (190, 775))

    game.spaceship_group.draw(screen)
    game.spaceship_group.sprite.lasers_group.draw(screen)
    for obstacle in game.obstacles:
        obstacle.blocks_group.draw(screen)
    game.aliens_group.draw(screen)
    game.alien_lasers_group.draw(screen)
    game.mystery_ship_group.draw(screen)

    pygame.draw.rect(screen, (20, 20, 19), (GAME_VIEW_WIDTH, 0, PREVIEW_PANEL_WIDTH, 800))
    pygame.draw.line(screen, YELLOW, (GAME_VIEW_WIDTH, 0), (GAME_VIEW_WIDTH, 800), 2)
    camera_title = control_font.render("LIVE CAMERA / EYE INPUT", False, YELLOW)
    screen.blit(camera_title, (PREVIEW_X, 22))

    preview_frame = eye_frame.image.copy()
    if eye_frame.left_points is not None and eye_frame.right_points is not None:
        for points, color, label in (
            (eye_frame.left_points, (0, 220, 0), "L"),
            (eye_frame.right_points, (255, 180, 0), "R"),
        ):
            for point_x, point_y in points.astype(int):
                cv2.circle(preview_frame, (point_x, point_y), 3, color, -1, cv2.LINE_AA)
            center = points.mean(axis=0).astype(int)
            cv2.putText(
                preview_frame,
                label,
                (int(center[0]), int(center[1]) - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )

    preview_frame = cv2.resize(
        preview_frame, (PREVIEW_WIDTH, PREVIEW_HEIGHT), interpolation=cv2.INTER_AREA
    )
    preview_rgb = cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB)
    preview_surface = pygame.image.frombuffer(
        preview_rgb.tobytes(), (PREVIEW_WIDTH, PREVIEW_HEIGHT), "RGB"
    )
    screen.blit(preview_surface, (PREVIEW_X, 62))
    pygame.draw.rect(
        screen, YELLOW, (PREVIEW_X - 1, 61, PREVIEW_WIDTH + 2, PREVIEW_HEIGHT + 2), 1
    )

    input_mode = "PYTORCH" if eye_frame.model_enabled else "EAR BASELINE"
    screen.blit(control_font.render(f"MODEL: {input_mode}", False, YELLOW), (PREVIEW_X, 350))
    screen.blit(
        control_font.render(
            f"LEFT EYE: {eye_label(eye_frame.left_closed)}",
            False,
            eye_label_color(eye_frame.left_closed),
        ),
        (PREVIEW_X, 390),
    )
    screen.blit(
        control_font.render(
            f"RIGHT EYE: {eye_label(eye_frame.right_closed)}",
            False,
            eye_label_color(eye_frame.right_closed),
        ),
        (PREVIEW_X, 425),
    )
    if eye_frame.left_ear is not None and eye_frame.right_ear is not None:
        ear_text = control_font.render(
            f"EAR  L: {eye_frame.left_ear:.2f}   R: {eye_frame.right_ear:.2f}",
            False,
            (220, 220, 220),
        )
        screen.blit(ear_text, (PREVIEW_X, 470))

    instruction_lines = (
        "Wink one eye to move",
        "Close both eyes to fire",
        "Arrows / Space also work",
    )
    for line_index, line in enumerate(instruction_lines):
        instruction = control_font.render(line, False, (200, 200, 200))
        screen.blit(instruction, (PREVIEW_X, 540 + line_index * 32))

    pygame.display.update()
    clock.tick(60)

eye_input.close()
pygame.quit()
