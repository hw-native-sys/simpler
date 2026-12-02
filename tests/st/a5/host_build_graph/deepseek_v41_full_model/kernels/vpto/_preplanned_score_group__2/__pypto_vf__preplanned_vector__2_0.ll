; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare { <128 x i16>, <128 x i16> } @llvm.hivm.vdintlv.v128i16(<128 x i16>, <128 x i16>)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf__preplanned_vector__2_0(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 17408
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %33, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %34

7:                                                ; preds = %4
  %8 = sdiv i64 %1, 64
  %9 = mul i64 %8, 64
  %10 = icmp ne i64 %1, %9
  %11 = icmp slt i64 %1, 0
  %12 = icmp ne i1 %11, false
  %13 = and i1 %10, %12
  %14 = add i64 %8, -1
  %15 = select i1 %13, i64 %14, i64 %8
  %16 = call <256 x i1> @llvm.hivm.pset.b16(i32 8)
  br label %17

17:                                               ; preds = %20, %7
  %18 = phi i64 [ %31, %20 ], [ 0, %7 ]
  %19 = icmp slt i64 %18, %15
  br i1 %19, label %20, label %32

20:                                               ; preds = %17
  %21 = mul i64 %18, 64
  %22 = mul i64 %21, 4
  %23 = getelementptr i8, ptr addrspace(6) %0, i64 %22
  %24 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %23, i32 0, i32 0, i32 0)
  %25 = bitcast <64 x i32> %24 to <128 x i16>
  %26 = call { <128 x i16>, <128 x i16> } @llvm.hivm.vdintlv.v128i16(<128 x i16> %25, <128 x i16> %25)
  %27 = extractvalue { <128 x i16>, <128 x i16> } %26, 0
  %28 = extractvalue { <128 x i16>, <128 x i16> } %26, 1
  %29 = mul i64 %21, 2
  %30 = getelementptr i8, ptr addrspace(6) %3, i64 %29
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %27, ptr addrspace(6) %30, i32 0, i32 1, i32 0, <256 x i1> %16)
  call void @llvm.hivm.mem.bar.vv.all()
  %31 = add i64 %18, 1
  br label %17

32:                                               ; preds = %17
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %32
  %33 = add i64 %5, 1
  br label %4, !llvm.loop !1

34:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
