; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat, <256 x i1>, i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat>, <128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__score_prefix_vector__2_2(ptr addrspace(6) %0, i64 %1, i64 %2) #0 {
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 102592
  %5 = getelementptr bfloat, ptr addrspace(6) %0, i64 100352
  br label %6

6:                                                ; preds = %aivscope.latch, %3
  %7 = phi i64 [ %86, %aivscope.latch ], [ 0, %3 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %87

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %11 = mul i64 %1, 64
  %12 = mul i64 %2, 32
  %13 = call <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat 0xR0000, <256 x i1> %10, i32 1)
  br label %14

14:                                               ; preds = %25, %9
  %15 = phi i16 [ %84, %25 ], [ 0, %9 ]
  %16 = phi <128 x bfloat> [ %69, %25 ], [ %13, %9 ]
  %17 = phi <128 x bfloat> [ %70, %25 ], [ %13, %9 ]
  %18 = phi <128 x bfloat> [ %74, %25 ], [ %13, %9 ]
  %19 = phi <128 x bfloat> [ %78, %25 ], [ %13, %9 ]
  %20 = phi <128 x bfloat> [ %80, %25 ], [ %13, %9 ]
  %21 = phi <128 x bfloat> [ %81, %25 ], [ %13, %9 ]
  %22 = phi <128 x bfloat> [ %82, %25 ], [ %13, %9 ]
  %23 = phi <128 x bfloat> [ %83, %25 ], [ %13, %9 ]
  %24 = icmp slt i16 %15, 32
  br i1 %24, label %25, label %85

25:                                               ; preds = %14
  %26 = sext i16 %15 to i64
  %27 = add i64 %11, %26
  %28 = mul i64 %27, 512
  %29 = add i64 %28, 16384
  %30 = add i64 %28, 128
  %31 = add i64 %28, 256
  %32 = add i64 %28, 384
  %33 = add i64 %28, 16512
  %34 = add i64 %28, 16640
  %35 = add i64 %28, 16768
  %36 = mul i64 %28, 2
  %37 = getelementptr i8, ptr addrspace(6) %0, i64 %36
  %38 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %37, i32 0, i32 0, i32 0)
  %39 = mul i64 %30, 2
  %40 = getelementptr i8, ptr addrspace(6) %0, i64 %39
  %41 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %40, i32 0, i32 0, i32 0)
  %42 = mul i64 %31, 2
  %43 = getelementptr i8, ptr addrspace(6) %0, i64 %42
  %44 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %43, i32 0, i32 0, i32 0)
  %45 = mul i64 %32, 2
  %46 = getelementptr i8, ptr addrspace(6) %0, i64 %45
  %47 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %46, i32 0, i32 0, i32 0)
  %48 = mul i64 %29, 2
  %49 = getelementptr i8, ptr addrspace(6) %0, i64 %48
  %50 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %49, i32 0, i32 0, i32 0)
  %51 = mul i64 %33, 2
  %52 = getelementptr i8, ptr addrspace(6) %0, i64 %51
  %53 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %52, i32 0, i32 0, i32 0)
  %54 = mul i64 %34, 2
  %55 = getelementptr i8, ptr addrspace(6) %0, i64 %54
  %56 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %55, i32 0, i32 0, i32 0)
  %57 = add i64 %12, %26
  %58 = add i64 %57, 32
  %59 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %38, <128 x bfloat> %13, <256 x i1> %10)
  %60 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %41, <128 x bfloat> %13, <256 x i1> %10)
  %61 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %44, <128 x bfloat> %13, <256 x i1> %10)
  %62 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %47, <128 x bfloat> %13, <256 x i1> %10)
  %63 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %50, <128 x bfloat> %13, <256 x i1> %10)
  %64 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %53, <128 x bfloat> %13, <256 x i1> %10)
  %65 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %56, <128 x bfloat> %13, <256 x i1> %10)
  %66 = mul i64 %57, 2
  %67 = getelementptr i8, ptr addrspace(6) %4, i64 %66
  %68 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %67, i32 0, i32 2, i32 0)
  %69 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %16, <128 x bfloat> %59, <128 x bfloat> %68, <256 x i1> %10)
  %70 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %17, <128 x bfloat> %60, <128 x bfloat> %68, <256 x i1> %10)
  %71 = mul i64 %35, 2
  %72 = getelementptr i8, ptr addrspace(6) %0, i64 %71
  %73 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %72, i32 0, i32 0, i32 0)
  %74 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %18, <128 x bfloat> %61, <128 x bfloat> %68, <256 x i1> %10)
  %75 = mul i64 %58, 2
  %76 = getelementptr i8, ptr addrspace(6) %4, i64 %75
  %77 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %76, i32 0, i32 2, i32 0)
  %78 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %19, <128 x bfloat> %62, <128 x bfloat> %68, <256 x i1> %10)
  %79 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %73, <128 x bfloat> %13, <256 x i1> %10)
  %80 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %20, <128 x bfloat> %63, <128 x bfloat> %77, <256 x i1> %10)
  %81 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %21, <128 x bfloat> %64, <128 x bfloat> %77, <256 x i1> %10)
  %82 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %22, <128 x bfloat> %65, <128 x bfloat> %77, <256 x i1> %10)
  %83 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %23, <128 x bfloat> %79, <128 x bfloat> %77, <256 x i1> %10)
  %84 = add i16 %15, 1
  br label %14

85:                                               ; preds = %14
  call void @llvm.hivm.mem.bar.vld.vst()
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %16, ptr addrspace(6) %5, i32 0, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %17, ptr addrspace(6) %5, i32 256, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %18, ptr addrspace(6) %5, i32 512, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %19, ptr addrspace(6) %5, i32 768, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %20, ptr addrspace(6) %5, i32 1024, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %21, ptr addrspace(6) %5, i32 1280, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %22, ptr addrspace(6) %5, i32 1536, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %23, ptr addrspace(6) %5, i32 1792, i32 1, i32 0, <256 x i1> %10)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %85
  %86 = add i64 %7, 1
  br label %6, !llvm.loop !1

87:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
