; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat, <256 x i1>, i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat>, <128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__score_prefix_vector__2_3(ptr addrspace(6) %0, i64 %1, i64 %2) #0 {
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 102592
  %5 = getelementptr bfloat, ptr addrspace(6) %0, i64 101376
  br label %6

6:                                                ; preds = %aivscope.latch, %3
  %7 = phi i64 [ %54, %aivscope.latch ], [ 0, %3 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %55

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %11 = mul i64 %1, 64
  %12 = mul i64 %2, 32
  %13 = call <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat 0xR0000, <256 x i1> %10, i32 1)
  br label %14

14:                                               ; preds = %21, %9
  %15 = phi i16 [ %52, %21 ], [ 0, %9 ]
  %16 = phi <128 x bfloat> [ %48, %21 ], [ %13, %9 ]
  %17 = phi <128 x bfloat> [ %49, %21 ], [ %13, %9 ]
  %18 = phi <128 x bfloat> [ %50, %21 ], [ %13, %9 ]
  %19 = phi <128 x bfloat> [ %51, %21 ], [ %13, %9 ]
  %20 = icmp slt i16 %15, 32
  br i1 %20, label %21, label %53

21:                                               ; preds = %14
  %22 = sext i16 %15 to i64
  %23 = add i64 %11, %22
  %24 = mul i64 %23, 512
  %25 = add i64 %24, 128
  %26 = add i64 %24, 256
  %27 = add i64 %24, 384
  %28 = mul i64 %24, 2
  %29 = getelementptr i8, ptr addrspace(6) %0, i64 %28
  %30 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %29, i32 0, i32 0, i32 0)
  %31 = mul i64 %25, 2
  %32 = getelementptr i8, ptr addrspace(6) %0, i64 %31
  %33 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %32, i32 0, i32 0, i32 0)
  %34 = mul i64 %26, 2
  %35 = getelementptr i8, ptr addrspace(6) %0, i64 %34
  %36 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %35, i32 0, i32 0, i32 0)
  %37 = mul i64 %27, 2
  %38 = getelementptr i8, ptr addrspace(6) %0, i64 %37
  %39 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %38, i32 0, i32 0, i32 0)
  %40 = add i64 %12, %22
  %41 = mul i64 %40, 2
  %42 = getelementptr i8, ptr addrspace(6) %4, i64 %41
  %43 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %42, i32 0, i32 2, i32 0)
  %44 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %30, <128 x bfloat> %13, <256 x i1> %10)
  %45 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %33, <128 x bfloat> %13, <256 x i1> %10)
  %46 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %36, <128 x bfloat> %13, <256 x i1> %10)
  %47 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %39, <128 x bfloat> %13, <256 x i1> %10)
  %48 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %16, <128 x bfloat> %44, <128 x bfloat> %43, <256 x i1> %10)
  %49 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %17, <128 x bfloat> %45, <128 x bfloat> %43, <256 x i1> %10)
  %50 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %18, <128 x bfloat> %46, <128 x bfloat> %43, <256 x i1> %10)
  %51 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %19, <128 x bfloat> %47, <128 x bfloat> %43, <256 x i1> %10)
  %52 = add i16 %15, 1
  br label %14

53:                                               ; preds = %14
  call void @llvm.hivm.mem.bar.vld.vst()
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %16, ptr addrspace(6) %5, i32 0, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %17, ptr addrspace(6) %5, i32 256, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %18, ptr addrspace(6) %5, i32 512, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %19, ptr addrspace(6) %5, i32 768, i32 1, i32 0, <256 x i1> %10)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %53
  %54 = add i64 %7, 1
  br label %6, !llvm.loop !1

55:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
